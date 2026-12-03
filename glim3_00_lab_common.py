#!/usr/bin/env python3
"""Shared machinery for the GLIM3_00 algorithm laboratory.

The laboratory does not claim language-model quality. It rejects weak binary
state operators before Colab and only authorizes GLIM3_01 when a candidate is
Pareto-competitive on memory, interference, state, and operation efficiency,
and also survives a tiny closed-loop Korean grammar.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

import GLIM3_00_LOCAL_BINARY_DYNAMICS_SEARCH as legacy


ROOT = Path(__file__).resolve().parent
OLD_LEDGER = ROOT / "glim3_00_local_search_results.json"

STAGE_A_RESULTS = ROOT / "glim3_00a_synthetic_memory_results.json"
STAGE_B_RESULTS = ROOT / "glim3_00b_failure_anatomy_results.json"
STAGE_C_RESULTS = ROOT / "glim3_00c_operator_foundry_results.json"
STAGE_D_RESULTS = ROOT / "glim3_00d_pareto_results.json"
AUTHORIZATION_RESULTS = ROOT / "glim3_00_to_01_candidate.json"

SEED = 30300
FRAME_BITS = legacy.FRAME_BITS

MEMORY_CHARS = tuple(dict.fromkeys(
    "가나다라마바사아자차카타파하봄밤별꽃왕글뇌말비땅해길빛꿈산물불공책집문길"
))

SUBJECTS = (
    ("봄은", "꽃", "피운"),
    ("밤은", "별", "비춘"),
    ("왕은", "글", "만든"),
    ("뇌는", "말", "배운"),
    ("비는", "땅", "적신"),
    ("해는", "길", "밝힌"),
)
BRIDGES = ("그곳에서", "오늘에는", "오랜뒤에")
ADVERBS = ("조용히", "천천히")
MODE_MARKERS = ("첫", "둘")
GRAMMAR_BRIDGE = "표시뒤에는아주오래기다린뒤"
LANGUAGE_CONTROL_MARGIN = 0.05


def atomic_json(path: Path, payload: dict) -> None:
    legacy.atomic_json_dump(path, payload)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def candidate_from(config: dict) -> legacy.Candidate:
    return legacy.candidate_from_config(config)


def failed_01_candidate() -> legacy.Candidate:
    """Approximate the rejected GLIM3_01 counter+tape temporal formula."""
    return legacy.Candidate(
        bank_types=("counter", "counter", "delay", "delay"),
        sources=("content", "edge", "content", "content"),
        shifts=(2, 4, 6, 7),
        rotations=(0, 0, 0, 0),
        delta_mode="slot_level",
        base_write=1,
        delta_write=1,
        novelty_write=1,
        write_cap=3,
        counter_max=15,
        read_modes=("raw", "raw", "raw", "raw"),
    )


def seed_candidates(limit_old: int = 10) -> list[dict]:
    records: list[dict] = []
    seen: set[str] = set()

    def add(candidate: legacy.Candidate, origin: str, name: str | None = None) -> None:
        key = candidate.key()
        if key in seen:
            return
        seen.add(key)
        records.append(
            {
                "key": key,
                "name": name or key,
                "origin": origin,
                "label": candidate.label(),
                "config": asdict(candidate),
            }
        )

    add(failed_01_candidate(), "rejected_language_control", "rejected_glim3_01")
    for index, candidate in enumerate(legacy.anchor_candidates()):
        add(candidate, "anchor", f"anchor_{index:02d}")

    if OLD_LEDGER.exists():
        ledger = load_json(OLD_LEDGER)
        for row in ledger.get("leaderboard", [])[:limit_old]:
            entry = ledger.get("candidates", {}).get(row.get("key"), {})
            config = entry.get("config")
            if config is not None:
                add(candidate_from(config), "legacy_leader", f"legacy_{row['key']}")
    return records


def encode_chars(chars: Iterable[str]) -> torch.Tensor:
    frames = np.stack([legacy.encode_char_58bit(char) for char in chars])
    return torch.from_numpy(frames.astype(np.int32, copy=False))


def encode_text(text: str) -> torch.Tensor:
    return encode_chars(text)


def _limit_rows(x: torch.Tensor, y: torch.Tensor, limit: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if x.size(0) <= limit:
        return x, y
    generator = torch.Generator().manual_seed(seed)
    keep = torch.randperm(x.size(0), generator=generator)[:limit]
    return x[keep], y[keep]


def fit_ridge(x: torch.Tensor, y: torch.Tensor, ridge: float = 0.10) -> dict[str, torch.Tensor]:
    x = x.float().cpu()
    y = y.float().cpu()
    mean = x.mean(dim=0, keepdim=True)
    scale = x.std(dim=0, keepdim=True, unbiased=False).clamp_min(0.05)
    normalized = (x - mean) / scale
    augmented = torch.cat((normalized, torch.ones(normalized.size(0), 1)), dim=1)
    gram = augmented.T @ augmented
    identity = torch.eye(gram.size(0), dtype=gram.dtype)
    identity[-1, -1] = 0.0
    weights = torch.linalg.solve(gram + ridge * identity, augmented.T @ y)
    return {"mean": mean, "scale": scale, "weights": weights}


def ridge_predict(model: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    x = x.float().cpu()
    normalized = (x - model["mean"]) / model["scale"]
    augmented = torch.cat((normalized, torch.ones(normalized.size(0), 1)), dim=1)
    return augmented @ model["weights"]


def balanced_bit_accuracy(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return legacy._balanced_bit_accuracy(prediction, target)


@torch.inference_mode()
def memory_and_interference_metrics(
    candidate: legacy.Candidate,
    *,
    smoke: bool = False,
    seed: int = SEED,
) -> dict:
    vocab = encode_chars(MEMORY_CHARS)
    generator = torch.Generator().manual_seed(seed + int(candidate.key()[:8], 16))
    batch = 32 if smoke else 72
    length = 40 if smoke else 72
    train_batch = int(batch * 2 / 3)
    ids = torch.randint(0, vocab.size(0), (batch, length), generator=generator)
    frames = vocab[ids]
    features = legacy.simulate(candidate, frames, retain_all=True).cpu()

    lag_scores: dict[str, float] = {}
    lags = (4, 16) if smoke else (4, 16, 32)
    for lag in lags:
        train_x = features[:train_batch, lag:].reshape(-1, features.size(-1))
        train_y = frames[:train_batch, :-lag].reshape(-1, FRAME_BITS)
        test_x = features[train_batch:, lag:].reshape(-1, features.size(-1))
        test_y = frames[train_batch:, :-lag].reshape(-1, FRAME_BITS)
        train_x, train_y = _limit_rows(train_x, train_y, 4096, seed + lag)
        model = fit_ridge(train_x, train_y)
        lag_scores[f"lag{lag}"] = balanced_bit_accuracy(ridge_predict(model, test_x), test_y)

    distances = (8, 24) if smoke else (8, 24, 48)
    interference_train_x: list[torch.Tensor] = []
    interference_train_y: list[torch.Tensor] = []
    interference_tests: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    per_distance = 48 if smoke else 96
    split = int(per_distance * 2 / 3)
    for distance in distances:
        target_ids = torch.randint(0, vocab.size(0), (per_distance,), generator=generator)
        target = vocab[target_ids]
        distractor_ids = torch.randint(
            0, vocab.size(0), (per_distance, distance), generator=generator
        )
        distractors = vocab[distractor_ids]
        sequence = torch.cat((target[:, None, :], distractors), dim=1)
        final = legacy.simulate(candidate, sequence, retain_all=False).cpu()
        interference_train_x.append(final[:split])
        interference_train_y.append(target[:split])
        interference_tests[distance] = (final[split:], target[split:])

    interference_model = fit_ridge(
        torch.cat(interference_train_x), torch.cat(interference_train_y), ridge=0.15
    )
    interference_scores = {
        f"distance{distance}": balanced_bit_accuracy(
            ridge_predict(interference_model, test_x), test_y
        )
        for distance, (test_x, test_y) in interference_tests.items()
    }

    state_bits = legacy.candidate_state_bits(candidate)
    ops = legacy.candidate_ops_per_token(candidate)
    memory_accuracy = float(np.mean(list(lag_scores.values())))
    interference_resistance = float(min(interference_scores.values()))
    state_efficiency = min(1.0, (4 * FRAME_BITS * 2) / max(state_bits, 1))
    operation_efficiency = min(1.0, (FRAME_BITS * 8) / max(ops, 1))
    return {
        "memory_accuracy": memory_accuracy,
        "interference_resistance": interference_resistance,
        "state_efficiency": float(state_efficiency),
        "operation_efficiency": float(operation_efficiency),
        "state_bits": int(state_bits),
        "integer_ops_per_token": int(ops),
        "lag_scores": lag_scores,
        "interference_scores": interference_scores,
    }


def _ternary_signature(features: torch.Tensor) -> np.ndarray:
    return torch.sign(features).to(torch.int8).cpu().numpy()


def _terminal_equal_run(signatures: np.ndarray) -> int:
    run = 1
    for index in range(len(signatures) - 1, 0, -1):
        if np.array_equal(signatures[index], signatures[index - 1]):
            run += 1
        else:
            break
    return run


def _terminal_cycle(signatures: np.ndarray, max_period: int = 12) -> int:
    for period in range(1, min(max_period, len(signatures) // 3) + 1):
        if (
            np.array_equal(signatures[-period:], signatures[-2 * period : -period])
            and np.array_equal(signatures[-period:], signatures[-3 * period : -2 * period])
        ):
            return period
    return 0


@torch.inference_mode()
def anatomy_metrics(candidate: legacy.Candidate, *, smoke: bool = False, seed: int = SEED) -> dict:
    repeat_steps = 24 if smoke else 48
    warm = "봄비가내리는저녁"
    repeated = "그" * repeat_steps
    trace = legacy.simulate(candidate, encode_text(warm + repeated)[None], retain_all=True)
    recurrent = trace[0, len(warm) :, FRAME_BITS:]
    signatures = _ternary_signature(recurrent)
    terminal_run = _terminal_equal_run(signatures)
    cycle = _terminal_cycle(signatures)
    motion = float(
        torch.sign(recurrent[1:]).ne(torch.sign(recurrent[:-1])).float().mean().item()
    )
    unique_ratio = float(np.unique(signatures.reshape(len(signatures), -1), axis=0).shape[0] / len(signatures))

    prefix = warm + "그" * 12
    perturbed_text = prefix + "빛" + "그" * 12
    control_text = prefix + "그" + "그" * 12
    perturbed = legacy.simulate(candidate, encode_text(perturbed_text)[None], retain_all=True)[0, :, FRAME_BITS:]
    control = legacy.simulate(candidate, encode_text(control_text)[None], retain_all=True)[0, :, FRAME_BITS:]
    novel_index = len(prefix)
    response = float(
        torch.sign(perturbed[novel_index]).ne(torch.sign(perturbed[novel_index - 1])).float().mean().item()
    )
    persistence_index = min(novel_index + 4, perturbed.size(0) - 1)
    persistence = float(
        torch.sign(perturbed[persistence_index]).ne(torch.sign(control[persistence_index])).float().mean().item()
    )

    vocab = encode_chars(MEMORY_CHARS)
    generator = torch.Generator().manual_seed(seed + 91 + int(candidate.key()[:8], 16))
    order_batch = 24 if smoke else 64
    ids = torch.randint(0, vocab.size(0), (order_batch, 24), generator=generator)
    ordered = vocab[ids]
    permuted = torch.cat((torch.flip(ordered[:, :-1], dims=(1,)), ordered[:, -1:]), dim=1)
    ordered_final = legacy.simulate(candidate, ordered, retain_all=False)[:, FRAME_BITS:]
    permuted_final = legacy.simulate(candidate, permuted, retain_all=False)[:, FRAME_BITS:]
    order_sensitivity = float(
        torch.sign(ordered_final).ne(torch.sign(permuted_final)).float().mean().item()
    )

    fixed_point_risk = bool(terminal_run >= 8 and cycle in (0, 1))
    structural_pass = bool(
        not fixed_point_risk
        and response >= 0.03
        and persistence >= 0.005
        and order_sensitivity >= 0.01
    )
    return {
        "repeat_motion": motion,
        "repeat_unique_ratio": unique_ratio,
        "terminal_equal_run": int(terminal_run),
        "terminal_cycle_length": int(cycle),
        "perturbation_response": response,
        "perturbation_persistence": persistence,
        "order_sensitivity": order_sensitivity,
        "fixed_point_risk": fixed_point_risk,
        "structural_pass": structural_pass,
    }


def _grammar_sentence(subject_index: int, bridge_index: int, adverb_index: int) -> str:
    subject, obj, verb = SUBJECTS[subject_index]
    return f"{subject}{BRIDGES[bridge_index]}{obj}을{ADVERBS[adverb_index]}{verb}다."


def _grammar_vocab() -> tuple[str, ...]:
    chars: set[str] = set()
    for subject_index in range(len(SUBJECTS)):
        for mode in range(len(MODE_MARKERS)):
            chars.update(_state_grammar_sentence(subject_index, mode))
    return tuple(sorted(chars))


def _state_grammar_sentence(subject_index: int, mode: int) -> str:
    subject, obj, verb = SUBJECTS[subject_index]
    marker = MODE_MARKERS[mode]
    return f"{subject}{marker}{GRAMMAR_BRIDGE}{obj}을조용히{verb}다."


def _next_grammar_state(subject_index: int, mode: int, subject_count: int) -> tuple[int, int]:
    return (subject_index + 1 + 2 * mode) % subject_count, 1 - mode


def _state_grammar_stream(
    subject_index: int,
    mode: int,
    subject_count: int,
    sentence_count: int,
) -> str:
    pieces = []
    for _ in range(sentence_count):
        pieces.append(_state_grammar_sentence(subject_index, mode))
        subject_index, mode = _next_grammar_state(subject_index, mode, subject_count)
    return "".join(pieces)


def _repeat_ngram_ratio(text: str, n: int = 4) -> float:
    if len(text) < n:
        return 0.0
    grams = [text[index : index + n] for index in range(len(text) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def _prefix_ratio(prediction: str, target: str) -> float:
    same = 0
    for left, right in zip(prediction, target):
        if left != right:
            break
        same += 1
    return same / max(len(target), 1)


@torch.inference_mode()
def grammar_metrics(candidate: legacy.Candidate, *, smoke: bool = False) -> dict:
    vocab_chars = _grammar_vocab()
    char_to_id = {char: index for index, char in enumerate(vocab_chars)}
    frame_table = encode_chars(vocab_chars)
    train_x: list[torch.Tensor] = []
    train_y: list[int] = []
    test_x: list[torch.Tensor] = []
    test_y: list[int] = []
    heldout: list[tuple[str, str]] = []

    subject_count = 3 if smoke else len(SUBJECTS)
    sentence_count = 8 if smoke else 14
    horizon = 48 if smoke else 96
    for subject_index in range(subject_count):
        for mode in range(len(MODE_MARKERS)):
            stream = _state_grammar_stream(
                subject_index, mode, subject_count, sentence_count
            )
            split = int(len(stream) * 0.62)
            split = max(2, min(split, len(stream) - 2))
            features = legacy.simulate(
                candidate, encode_text(stream)[None], retain_all=True
            )[0].cpu()

            rows = features[:-1]
            targets = [char_to_id[char] for char in stream[1:]]
            train_x.append(rows[: split - 1])
            train_y.extend(targets[: split - 1])
            # Mode zero is deliberately more frequent. A state that loses the
            # early marker will therefore fall into the same dominant branch.
            if mode == 0:
                train_x.append(rows[: split - 1])
                train_y.extend(targets[: split - 1])
            test_x.append(rows[split:])
            test_y.extend(targets[split:])

            first_sentence = _state_grammar_sentence(subject_index, mode)
            prompt = SUBJECTS[subject_index][0] + MODE_MARKERS[mode] + GRAMMAR_BRIDGE
            long_stream = _state_grammar_stream(
                subject_index, mode, subject_count, sentence_count + 4
            )
            if not first_sentence.startswith(prompt):
                raise AssertionError("grammar prompt is not a sentence prefix")
            heldout.append((prompt, long_stream[len(prompt) : len(prompt) + horizon]))

    train_features = torch.cat(train_x)
    train_targets = torch.tensor(train_y, dtype=torch.long)
    one_hot = torch.nn.functional.one_hot(train_targets, num_classes=len(vocab_chars)).float()
    readout = fit_ridge(train_features, one_hot, ridge=0.20)
    teacher_logits = ridge_predict(readout, torch.cat(test_x))
    teacher_targets = torch.tensor(test_y, dtype=torch.long)
    teacher_accuracy = float(teacher_logits.argmax(dim=-1).eq(teacher_targets).float().mean().item())
    decision_chars = {
        *(subject[0][0] for subject in SUBJECTS[:subject_count]),
        *MODE_MARKERS,
        *(subject[1][0] for subject in SUBJECTS[:subject_count]),
        *(subject[2][0] for subject in SUBJECTS[:subject_count]),
    }
    decision_ids = torch.tensor(
        [char_to_id[char] for char in decision_chars], dtype=torch.long
    )
    teacher_decision_mask = torch.isin(teacher_targets, decision_ids)
    teacher_decision_accuracy = float(
        teacher_logits.argmax(dim=-1)[teacher_decision_mask]
        .eq(teacher_targets[teacher_decision_mask])
        .float()
        .mean()
        .item()
    )

    generations: dict[str, dict[str, str]] = {}
    char_accuracies: list[float] = []
    prefix_ratios: list[float] = []
    full_exact: list[float] = []
    dominant_ratios: list[float] = []
    repeat_ratios: list[float] = []
    target_dominant_ratios: list[float] = []
    target_repeat_ratios: list[float] = []
    decision_accuracies: list[float] = []
    for prompt, expected in heldout:
        dynamics = legacy.BinaryDynamics(candidate, 1, torch.device("cpu"))
        feature = None
        for char in prompt:
            feature = dynamics.step(encode_text(char)[None, 0])
        if feature is None:
            raise AssertionError("empty grammar prompt")
        generated: list[str] = []
        for _ in range(len(expected)):
            logits = ridge_predict(readout, feature.cpu())
            next_id = int(logits.argmax(dim=-1).item())
            next_char = vocab_chars[next_id]
            generated.append(next_char)
            feature = dynamics.step(frame_table[next_id : next_id + 1])
        prediction = "".join(generated)
        char_accuracy = sum(a == b for a, b in zip(prediction, expected)) / max(len(expected), 1)
        dominant = max(Counter(prediction).values(), default=0) / max(len(prediction), 1)
        target_dominant = max(Counter(expected).values(), default=0) / max(len(expected), 1)
        decision_positions = [
            index for index, char in enumerate(expected) if char in decision_chars
        ]
        decision_accuracy = (
            sum(prediction[index] == expected[index] for index in decision_positions)
            / max(len(decision_positions), 1)
        )
        char_accuracies.append(char_accuracy)
        prefix_ratios.append(_prefix_ratio(prediction, expected))
        full_exact.append(float(prediction == expected))
        dominant_ratios.append(dominant)
        repeat_ratios.append(_repeat_ngram_ratio(prediction))
        target_dominant_ratios.append(target_dominant)
        target_repeat_ratios.append(_repeat_ngram_ratio(expected))
        decision_accuracies.append(decision_accuracy)
        generations[prompt] = {"expected": expected, "generated": prediction}

    dominant_ratio = float(np.mean(dominant_ratios))
    repeat_ratio = float(np.mean(repeat_ratios))
    target_dominant_ratio = float(np.mean(target_dominant_ratios))
    target_repeat_ratio = float(np.mean(target_repeat_ratios))

    return {
        "teacher_accuracy": teacher_accuracy,
        "teacher_decision_accuracy": teacher_decision_accuracy,
        "closed_loop_char_accuracy": float(np.mean(char_accuracies)),
        "closed_loop_decision_accuracy": float(np.mean(decision_accuracies)),
        "closed_loop_prefix_ratio": float(np.mean(prefix_ratios)),
        "closed_loop_full_exact": float(np.mean(full_exact)),
        "dominant_token_ratio": dominant_ratio,
        "target_dominant_token_ratio": target_dominant_ratio,
        "dominant_token_excess": max(0.0, dominant_ratio - target_dominant_ratio),
        "repeat4_ratio": repeat_ratio,
        "target_repeat4_ratio": target_repeat_ratio,
        "repeat4_excess": max(0.0, repeat_ratio - target_repeat_ratio),
        "generations": generations,
    }


def evaluate_candidate(record: dict, *, smoke: bool = False, include_memory: bool = True) -> dict:
    candidate = candidate_from(record["config"])
    evaluated = dict(record)
    if include_memory or "axes" not in evaluated:
        evaluated["axes"] = memory_and_interference_metrics(candidate, smoke=smoke)
    evaluated["anatomy"] = anatomy_metrics(candidate, smoke=smoke)
    evaluated["grammar"] = grammar_metrics(candidate, smoke=smoke)
    evaluated["failure_reasons"] = failure_reasons(evaluated)
    return evaluated


def failure_reasons(record: dict) -> list[str]:
    axes = record.get("axes", {})
    anatomy = record.get("anatomy", {})
    grammar = record.get("grammar", {})
    reasons: list[str] = []
    if axes.get("memory_accuracy", 0.0) < 0.60:
        reasons.append("weak_memory")
    if axes.get("interference_resistance", 0.0) < 0.56:
        reasons.append("interference_loss")
    if axes.get("state_efficiency", 0.0) < 0.08:
        reasons.append("state_cost")
    if axes.get("operation_efficiency", 0.0) < 0.45:
        reasons.append("operation_cost")
    if anatomy.get("fixed_point_risk", True):
        reasons.append("fixed_point")
    if anatomy.get("order_sensitivity", 0.0) < 0.01:
        reasons.append("order_blind")
    if grammar.get("teacher_accuracy", 0.0) < 0.62:
        reasons.append("weak_grammar_readout")
    if grammar.get("closed_loop_char_accuracy", 0.0) < 0.35:
        reasons.append("closed_loop_failure")
    if grammar.get("closed_loop_decision_accuracy", 0.0) < 0.65:
        reasons.append("decision_failure")
    if grammar.get("dominant_token_excess", 1.0) > 0.15 or grammar.get("repeat4_excess", 1.0) > 0.15:
        reasons.append("attractor")
    return reasons


def passes_language_veto(record: dict) -> bool:
    grammar = record["grammar"]
    anatomy = record["anatomy"]
    return bool(
        grammar["teacher_accuracy"] >= 0.62
        and grammar["closed_loop_char_accuracy"] >= 0.35
        and grammar["closed_loop_decision_accuracy"] >= 0.65
        and grammar["dominant_token_excess"] <= 0.15
        and grammar["repeat4_excess"] <= 0.15
        and not anatomy["fixed_point_risk"]
        and anatomy["order_sensitivity"] >= 0.01
    )


PARETO_AXES = (
    "memory_accuracy",
    "interference_resistance",
    "state_efficiency",
    "operation_efficiency",
)


def dominates(left: dict, right: dict) -> bool:
    left_axes = left["axes"]
    right_axes = right["axes"]
    no_worse = all(left_axes[axis] >= right_axes[axis] for axis in PARETO_AXES)
    better = any(left_axes[axis] > right_axes[axis] for axis in PARETO_AXES)
    return no_worse and better


def pareto_front(records: list[dict]) -> list[dict]:
    return [
        record
        for record in records
        if not any(
            other["key"] != record["key"] and dominates(other, record)
            for other in records
        )
    ]


def preliminary_score(record: dict) -> float:
    axes = record["axes"]
    grammar = record.get("grammar", {})
    anatomy = record.get("anatomy", {})
    return float(
        0.24 * axes["memory_accuracy"]
        + 0.24 * axes["interference_resistance"]
        + 0.12 * axes["state_efficiency"]
        + 0.12 * axes["operation_efficiency"]
        + 0.08 * grammar.get("closed_loop_char_accuracy", 0.0)
        + 0.10 * grammar.get("closed_loop_decision_accuracy", 0.0)
        + 0.10 * anatomy.get("order_sensitivity", 0.0)
        - 0.15 * float(anatomy.get("fixed_point_risk", True))
    )


def repair_candidate(
    parent: legacy.Candidate,
    reason: str,
    rng: random.Random,
) -> legacy.Candidate:
    config = asdict(parent)
    for field in ("bank_types", "sources", "shifts", "rotations", "read_modes"):
        config[field] = list(config[field])
    index = rng.randrange(legacy.N_BANKS)
    if reason in ("fixed_point", "attractor", "closed_loop_failure", "decision_failure"):
        config["bank_types"][index] = rng.choice(("xor", "delay"))
        config["rotations"][index] = rng.choice((1, 3, 5, 7))
        config["read_modes"][index] = rng.choice(("bind", "mismatch"))
        config["base_write"] = 1
    elif reason in ("interference_loss", "weak_memory"):
        config["bank_types"][index] = rng.choice(("counter", "ab", "delay"))
        config["shifts"][index] = rng.choice((4, 5, 6, 7))
        config["sources"][index] = rng.choice(("content", "bound"))
        config["novelty_write"] = max(1, int(config["novelty_write"]))
    elif reason == "order_blind":
        config["bank_types"][index] = "xor"
        config["sources"][index] = "bound"
        config["rotations"][index] = rng.choice((1, 3, 5, 7))
        config["read_modes"][index] = "bind"
    elif reason in ("state_cost", "operation_cost"):
        config["bank_types"][index] = rng.choice(("last", "xor"))
        config["shifts"][index] = 0
        config["counter_max"] = rng.choice((7, 15))
    else:
        return legacy.mutate_candidate(parent, rng)
    return candidate_from(config)


def generate_children(records: list[dict], count: int, seed: int = SEED + 300) -> list[dict]:
    rng = random.Random(seed)
    ranked = sorted(records, key=preliminary_score, reverse=True)
    parent_pool = ranked[: max(2, min(8, len(ranked)))]
    children: list[dict] = []
    seen = {record["key"] for record in records}
    attempts = 0
    while len(children) < count and attempts < count * 30:
        attempts += 1
        parent_record = rng.choice(parent_pool)
        parent = candidate_from(parent_record["config"])
        reasons = parent_record.get("failure_reasons") or ["mutation"]
        reason = rng.choice(reasons)
        if attempts % 4 == 0 and len(parent_pool) > 1:
            other_record = rng.choice([item for item in parent_pool if item["key"] != parent_record["key"]])
            child = legacy.crossover_candidates(parent, candidate_from(other_record["config"]), rng)
            method = "crossover"
            lineage = [parent_record["key"], other_record["key"]]
        else:
            child = repair_candidate(parent, reason, rng)
            if attempts % 3 == 0:
                child = legacy.mutate_candidate(child, rng)
            method = f"repair:{reason}"
            lineage = [parent_record["key"]]
        key = child.key()
        if key in seen:
            continue
        seen.add(key)
        children.append(
            {
                "key": key,
                "name": f"generated_{len(children):03d}",
                "origin": "failure_directed_generation",
                "label": child.label(),
                "config": asdict(child),
                "lineage": lineage,
                "generation_method": method,
            }
        )
    return children


def compact_record(record: dict) -> dict:
    return {
        "key": record["key"],
        "name": record.get("name", record["key"]),
        "origin": record.get("origin"),
        "label": record.get("label"),
        "config": record["config"],
        "lineage": record.get("lineage", []),
        "generation_method": record.get("generation_method"),
        "axes": record.get("axes"),
        "anatomy": record.get("anatomy"),
        "grammar": record.get("grammar"),
        "failure_reasons": record.get("failure_reasons", []),
    }


def print_record(prefix: str, record: dict) -> None:
    axes = record.get("axes", {})
    grammar = record.get("grammar", {})
    anatomy = record.get("anatomy", {})
    print(
        f"[{prefix}/{record['name']}] mem={axes.get('memory_accuracy', 0):.3f} "
        f"int={axes.get('interference_resistance', 0):.3f} "
        f"state={axes.get('state_efficiency', 0):.3f} ops={axes.get('operation_efficiency', 0):.3f} "
        f"grammar={grammar.get('closed_loop_char_accuracy', 0):.3f} "
        f"decision={grammar.get('closed_loop_decision_accuracy', 0):.3f} "
        f"dom={grammar.get('dominant_token_ratio', 0):.3f} "
        f"fixed={anatomy.get('fixed_point_risk', False)}"
    )
