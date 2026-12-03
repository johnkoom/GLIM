#!/usr/bin/env python3
"""GLIM4-02 BITPS: one sealed branch-interactive relation-state mechanism gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as g401


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "GLIM4_02_BITPS_ONE_MECHANISM_CONTRACT_2026-08-28.md"
REDUCTION = ROOT / "GLIM4_02_BITPS_PRE_EXPERIMENT_REDUCTION_2026-08-28.md"
DEFAULT_OUTPUT = ROOT / "GLIM4_02_BITPS_ONE_MECHANISM_RESULT_2026-08-28.json"
SCHEMA = "GLIM4_02_BITPS_ONE_MECHANISM_V1"
SEED = 402_828_01
CUE_POOL = 32
VALUE_POOL = 32
PAIRS = 6
TRAIN_EPISODES = 2_048
TEST_EPISODES = 512
ADDRESS_WIDTH = 12
PREFIX_WIDTH = 12
BATCH = 64
STEPS = 300
LEARNING_RATE = 2.0e-3
EVENTS = 16
DECAY = 0.97


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in arrays:
        contiguous = np.ascontiguousarray(value)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def stable_seed(*parts: Any) -> int:
    payload = "|".join(str(value) for value in (SEED,) + parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def phase_ids(bits: str) -> list[int]:
    if not bits:
        raise ValueError("empty GLIM program")
    if bits[0] == "0":
        if len(bits) != 5:
            raise ValueError("invalid special program")
        return [0] + [7] * 4
    phases = [0]
    cursor = 1
    phases.extend([1] * 5)
    cho_length = int(bits[cursor : cursor + 5], 2)
    cursor += 5
    phases.extend([2] * cho_length)
    cursor += cho_length
    phases.extend([3] * 4)
    jung_length = int(bits[cursor : cursor + 4], 2)
    cursor += 4
    phases.extend([4] * jung_length)
    cursor += jung_length
    phases.extend([5] * 5)
    jong_length = int(bits[cursor : cursor + 5], 2)
    cursor += 5
    phases.extend([6] * jong_length)
    cursor += jong_length
    if cursor != len(bits) or len(phases) != len(bits):
        raise ValueError("GLIM phase parser mismatch")
    return phases


@dataclass(frozen=True)
class Program:
    character: str
    bits: tuple[int, ...]
    events: tuple[int, ...]
    choices: tuple[bool, ...]
    nodes: tuple[int, ...]


def build_program(character: str, grammar: g401.LegalGrammar) -> Program:
    bits_text = g713.encode_variable(character)
    raw_choices, raw_nodes = grammar.choices_for_word(int(bits_text, 2), len(bits_text))
    phases = phase_ids(bits_text)
    bits = tuple(int(value) for value in bits_text)
    events = tuple(phase * 2 + bit for phase, bit in zip(phases, bits))
    if max(events) >= EVENTS:
        raise RuntimeError("event id escaped sealed event count")
    return Program(
        character=character,
        bits=bits,
        events=events,
        choices=tuple(bool(value) for value in raw_choices),
        nodes=tuple(int(value) for value in raw_nodes),
    )


def select_pools(grammar: g401.LegalGrammar) -> tuple[list[Program], list[Program], dict[str, Any]]:
    characters = [chr(0xAC00 + index) for index in range(g714.LEGAL_HANGUL)]
    characters.sort(key=lambda value: hashlib.sha256(f"{SEED}:{value}".encode("utf-8")).digest())
    selected = [build_program(value, grammar) for value in characters[: CUE_POOL + VALUE_POOL]]
    cues = selected[:CUE_POOL]
    values = selected[CUE_POOL:]
    return cues, values, {
        "cue_characters": "".join(row.character for row in cues),
        "value_characters": "".join(row.character for row in values),
        "disjoint": not ({row.character for row in cues} & {row.character for row in values}),
        "cue_lengths": [len(row.bits) for row in cues],
        "value_lengths": [len(row.bits) for row in values],
        "cue_choice_counts": [sum(row.choices) for row in cues],
        "value_choice_counts": [sum(row.choices) for row in values],
    }


@dataclass(frozen=True)
class Episodes:
    cues: np.ndarray
    values: np.ndarray
    query_slots: np.ndarray

    @property
    def count(self) -> int:
        return int(self.cues.shape[0])


def make_episodes(count: int, tag: str) -> Episodes:
    rng = np.random.default_rng(stable_seed(tag))
    cues = np.empty((count, PAIRS), dtype=np.int64)
    values = np.empty((count, PAIRS), dtype=np.int64)
    query_slots = rng.integers(0, PAIRS, size=count, dtype=np.int64)
    for row in range(count):
        cues[row] = rng.choice(CUE_POOL, size=PAIRS, replace=False)
        values[row] = rng.choice(VALUE_POOL, size=PAIRS, replace=False)
        order = rng.permutation(PAIRS)
        cues[row] = cues[row, order]
        values[row] = values[row, order]
        query_slots[row] = int(np.flatnonzero(order == query_slots[row])[0])
    return Episodes(cues=cues, values=values, query_slots=query_slots)


def episode_audit(train: Episodes, test: Episodes) -> dict[str, Any]:
    def query_pairs(rows: Episodes) -> tuple[np.ndarray, np.ndarray]:
        index = np.arange(rows.count)
        return rows.cues[index, rows.query_slots], rows.values[index, rows.query_slots]

    train_cue, train_value = query_pairs(train)
    test_cue, test_value = query_pairs(test)
    contingency = np.zeros((CUE_POOL, VALUE_POOL), dtype=np.int64)
    np.add.at(contingency, (train_cue, train_value), 1)
    joint = contingency / max(contingency.sum(), 1)
    pc = joint.sum(axis=1, keepdims=True)
    pv = joint.sum(axis=0, keepdims=True)
    expected = pc @ pv
    mask = joint > 0
    mutual_information = float(np.sum(joint[mask] * np.log2(joint[mask] / expected[mask])))
    return {
        "train_sha256": array_sha256(train.cues, train.values, train.query_slots),
        "test_sha256": array_sha256(test.cues, test.values, test.query_slots),
        "hashes_different": array_sha256(train.cues, train.values, train.query_slots)
        != array_sha256(test.cues, test.values, test.query_slots),
        "generation": "cue and value sampled independently without replacement per episode",
        "query_pair_mutual_information_bits_train": mutual_information,
        "normalized_mutual_information_train": mutual_information / math.log2(VALUE_POOL),
        "all_pairs_unique_within_episode": bool(
            all(len(set(row.tolist())) == PAIRS for row in train.cues)
            and all(len(set(row.tolist())) == PAIRS for row in train.values)
            and all(len(set(row.tolist())) == PAIRS for row in test.cues)
            and all(len(set(row.tolist())) == PAIRS for row in test.values)
        ),
        "query_cue_test_sha256": array_sha256(test_cue),
        "query_value_test_sha256": array_sha256(test_value),
    }


def padded_program_arrays(programs: list[Program], device: torch.device) -> dict[str, torch.Tensor]:
    width = max(len(row.bits) for row in programs)
    bits = np.zeros((len(programs), width), dtype=np.int64)
    events = np.zeros((len(programs), width), dtype=np.int64)
    choices = np.zeros((len(programs), width), dtype=np.bool_)
    valid = np.zeros((len(programs), width), dtype=np.bool_)
    for index, row in enumerate(programs):
        length = len(row.bits)
        bits[index, :length] = row.bits
        events[index, :length] = row.events
        choices[index, :length] = row.choices
        valid[index, :length] = True
    return {
        "bits": torch.from_numpy(bits).to(device),
        "events": torch.from_numpy(events).to(device),
        "choices": torch.from_numpy(choices).to(device),
        "valid": torch.from_numpy(valid).to(device),
    }


def reflect(state: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    vector = F.normalize(vector, dim=-1)
    projection = (state * vector).sum(dim=-1, keepdim=True)
    return state - 2.0 * projection * vector


def apply_events(
    state: torch.Tensor,
    event_ids: torch.Tensor,
    active: torch.Tensor,
    vectors: torch.Tensor,
    event_permutation: torch.Tensor | None = None,
) -> torch.Tensor:
    if event_permutation is not None:
        event_ids = event_permutation[event_ids]
    result = state
    for event in range(EVENTS):
        mask = active & (event_ids == event)
        if bool(mask.any()):
            candidate = reflect(result, vectors[event].expand_as(result))
            result = torch.where(mask.unsqueeze(-1), candidate, result)
    return result


class BITPS(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(SEED)
        self.address_vectors = nn.Parameter(torch.randn(EVENTS, ADDRESS_WIDTH, generator=generator))
        self.prefix_vectors = nn.Parameter(torch.randn(EVENTS, PREFIX_WIDTH, generator=generator))
        self.address_start = nn.Parameter(torch.randn(ADDRESS_WIDTH, generator=generator))
        self.prefix_start = nn.Parameter(torch.randn(PREFIX_WIDTH, generator=generator))
        self.metric_raw = nn.Parameter(torch.zeros(ADDRESS_WIDTH * PREFIX_WIDTH))
        self.log_beta = nn.Parameter(torch.tensor(math.log(0.20), dtype=torch.float32))

    @property
    def joint_width(self) -> int:
        return ADDRESS_WIDTH * PREFIX_WIDTH

    def cue_states(self, cue_arrays: dict[str, torch.Tensor]) -> torch.Tensor:
        rows = cue_arrays["events"].shape[0]
        state = F.normalize(self.address_start, dim=0).expand(rows, -1)
        for position in range(cue_arrays["events"].shape[1]):
            state = apply_events(
                state,
                cue_arrays["events"][:, position],
                cue_arrays["valid"][:, position],
                self.address_vectors,
            )
        return state

    def joint(self, prefix: torch.Tensor, address: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nr,nd->nrd", prefix, address).reshape(len(prefix), -1)

    def build_memory(
        self,
        cue_state: torch.Tensor,
        cues: torch.Tensor,
        values: torch.Tensor,
        value_arrays: dict[str, torch.Tensor],
        prefix_constant: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        episodes, pairs = cues.shape
        flat_cues = cues.reshape(-1)
        flat_values = values.reshape(-1)
        address = cue_state[flat_cues]
        prefix = F.normalize(self.prefix_start, dim=0).expand(len(flat_cues), -1)
        row_index = torch.arange(episodes, device=cues.device).repeat_interleave(pairs)
        c0 = torch.zeros(episodes, self.joint_width, device=cues.device)
        c1 = torch.zeros_like(c0)
        events = value_arrays["events"][flat_values]
        bits = value_arrays["bits"][flat_values]
        choices = value_arrays["choices"][flat_values]
        valid = value_arrays["valid"][flat_values]
        for position in range(events.shape[1]):
            active = valid[:, position]
            choice = choices[:, position] & active
            if bool(choice.any()):
                z = self.joint(prefix, address)
                zero = choice & (bits[:, position] == 0)
                one = choice & (bits[:, position] == 1)
                if bool(zero.any()):
                    c0 = c0.index_add(0, row_index[zero], z[zero])
                if bool(one.any()):
                    c1 = c1.index_add(0, row_index[one], z[one])
            if not prefix_constant:
                prefix = apply_events(
                    prefix, events[:, position], active, self.prefix_vectors,
                )
        return c0, c1

    def query(
        self,
        cue_state: torch.Tensor,
        cues: torch.Tensor,
        values: torch.Tensor,
        query_slots: torch.Tensor,
        c0: torch.Tensor,
        c1: torch.Tensor,
        value_arrays: dict[str, torch.Tensor],
        query_mode: str = "aligned",
        prefix_constant: bool = False,
        prefix_event_permutation: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        episodes = cues.shape[0]
        rows = torch.arange(episodes, device=cues.device)
        target_values = values[rows, query_slots]
        if query_mode == "address_permute":
            query_cues = cues[rows, (query_slots + 1) % cues.shape[1]]
            address = cue_state[query_cues]
        elif query_mode == "query_remove":
            address = cue_state[cues].mean(dim=1)
        else:
            query_cues = cues[rows, query_slots]
            address = cue_state[query_cues]
        prefix = F.normalize(self.prefix_start, dim=0).expand(episodes, -1)
        events = value_arrays["events"][target_values]
        bits = value_arrays["bits"][target_values]
        choices = value_arrays["choices"][target_values]
        valid = value_arrays["valid"][target_values]
        metric = F.softplus(self.metric_raw) + 1.0e-4
        metric = metric / metric.mean()
        beta = self.log_beta.exp().clamp(1.0e-3, 100.0)
        loss_sum = torch.zeros((), device=cues.device)
        correct_bits = torch.zeros((), device=cues.device)
        choice_count = torch.zeros((), device=cues.device)
        exact = torch.ones(episodes, dtype=torch.bool, device=cues.device)
        prior_scores: torch.Tensor | None = None
        prefix_different = torch.zeros((), device=cues.device)
        prefix_comparisons = torch.zeros((), device=cues.device)
        for position in range(events.shape[1]):
            active = valid[:, position]
            choice = choices[:, position] & active
            if bool(choice.any()):
                z = self.joint(prefix, address) * metric
                scores = torch.stack(
                    ((z * c0).sum(dim=-1), (z * c1).sum(dim=-1)), dim=-1,
                ) * (beta / math.sqrt(self.joint_width))
                selected_scores = scores[choice]
                selected_targets = bits[choice, position]
                loss_sum = loss_sum + F.cross_entropy(selected_scores, selected_targets, reduction="sum")
                predictions = selected_scores.argmax(dim=-1)
                bit_correct = predictions == selected_targets
                correct_bits = correct_bits + bit_correct.float().sum()
                choice_count = choice_count + float(int(choice.sum()))
                exact[choice] &= bit_correct
                if prior_scores is not None:
                    comparable = choice
                    if bool(comparable.any()):
                        difference = (scores[comparable] - prior_scores[comparable]).abs().amax(dim=-1)
                        prefix_different = prefix_different + (difference > 1.0e-6).float().sum()
                        prefix_comparisons = prefix_comparisons + float(int(comparable.sum()))
                prior_scores = scores
            if not prefix_constant:
                prefix = apply_events(
                    prefix,
                    events[:, position],
                    active,
                    self.prefix_vectors,
                    prefix_event_permutation,
                )
        return {
            "loss_nats": loss_sum / choice_count.clamp_min(1.0),
            "loss_bits": loss_sum / choice_count.clamp_min(1.0) / math.log(2.0),
            "bit_accuracy": correct_bits / choice_count.clamp_min(1.0),
            "character_accuracy": exact.float().mean(),
            "choice_count": choice_count,
            "prefix_read_difference_rate": prefix_different / prefix_comparisons.clamp_min(1.0),
        }


def tensor_batch(rows: Episodes, indices: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(rows.cues[indices]).to(device),
        torch.from_numpy(rows.values[indices]).to(device),
        torch.from_numpy(rows.query_slots[indices]).to(device),
    )


@torch.no_grad()
def evaluate(
    model: BITPS,
    episodes: Episodes,
    cue_arrays: dict[str, torch.Tensor],
    value_arrays: dict[str, torch.Tensor],
    device: torch.device,
    mode: str,
) -> dict[str, float]:
    model.eval()
    totals = {
        "loss_bits": 0.0,
        "bit_accuracy": 0.0,
        "character_accuracy": 0.0,
        "choice_count": 0.0,
        "prefix_read_difference_rate": 0.0,
        "episodes": 0.0,
    }
    cue_state = model.cue_states(cue_arrays)
    for begin in range(0, episodes.count, BATCH):
        end = min(begin + BATCH, episodes.count)
        index = np.arange(begin, end)
        cues, values, query_slots = tensor_batch(episodes, index, device)
        memory_values = values
        prefix_constant = mode == "PREFIX_CONSTANT"
        if mode == "CONTENT_PERMUTE":
            memory_values = torch.roll(values, shifts=1, dims=1)
        c0, c1 = model.build_memory(
            cue_state, cues, memory_values, value_arrays,
            prefix_constant=prefix_constant,
        )
        query_mode = "aligned"
        if mode == "ADDRESS_PERMUTE":
            query_mode = "address_permute"
        elif mode == "QUERY_REMOVE":
            query_mode = "query_remove"
        elif mode == "RESET":
            c0 = torch.zeros_like(c0)
            c1 = torch.zeros_like(c1)
        metrics = model.query(
            cue_state, cues, values, query_slots, c0, c1, value_arrays,
            query_mode=query_mode,
            prefix_constant=prefix_constant,
        )
        size = end - begin
        choices = float(metrics["choice_count"].cpu())
        totals["loss_bits"] += float(metrics["loss_bits"].cpu()) * choices
        totals["bit_accuracy"] += float(metrics["bit_accuracy"].cpu()) * choices
        totals["character_accuracy"] += float(metrics["character_accuracy"].cpu()) * size
        totals["prefix_read_difference_rate"] += float(
            metrics["prefix_read_difference_rate"].cpu()
        ) * size
        totals["choice_count"] += choices
        totals["episodes"] += size
    return {
        "loss_bits_per_choice": totals["loss_bits"] / max(totals["choice_count"], 1.0),
        "bit_accuracy": totals["bit_accuracy"] / max(totals["choice_count"], 1.0),
        "exact_character_accuracy": totals["character_accuracy"] / max(totals["episodes"], 1.0),
        "choice_count": totals["choice_count"],
        "prefix_read_difference_rate": totals["prefix_read_difference_rate"] / max(totals["episodes"], 1.0),
    }


def householder_matrix(vector: np.ndarray) -> np.ndarray:
    value = vector.astype(np.float64, copy=True)
    value /= np.linalg.norm(value)
    return np.eye(len(value), dtype=np.float64) - 2.0 * np.outer(value, value)


def choice_steps(program: Program, prefix_vectors: np.ndarray) -> list[tuple[int, np.ndarray]]:
    matrices = [householder_matrix(prefix_vectors[event]) for event in range(EVENTS)]
    choice_positions = [index for index, value in enumerate(program.choices) if value]
    steps: list[tuple[int, np.ndarray]] = []
    for choice_index, position in enumerate(choice_positions):
        end = choice_positions[choice_index + 1] if choice_index + 1 < len(choice_positions) else len(program.bits)
        transform = np.eye(PREFIX_WIDTH, dtype=np.float64)
        for cursor in range(position, end):
            transform = matrices[program.events[cursor]] @ transform
        joint_transform = np.kron(transform, np.eye(ADDRESS_WIDTH, dtype=np.float64))
        steps.append((program.bits[position], joint_transform))
    return steps


def summarize_steps(steps: list[tuple[int, np.ndarray]]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    joint = ADDRESS_WIDTH * PREFIX_WIDTH
    k_total = np.eye(joint, dtype=np.float64)
    g0 = np.zeros((joint, joint), dtype=np.float64)
    g1 = np.zeros_like(g0)
    count = 0
    for bit, k_step in steps:
        g0 *= DECAY
        g1 *= DECAY
        if bit == 0:
            g0 += k_total
        else:
            g1 += k_total
        k_total = k_step @ k_total
        count += 1
    return count, k_total, g0, g1


def compose_summaries(
    first: tuple[int, np.ndarray, np.ndarray, np.ndarray],
    second: tuple[int, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    na, ka, g0a, g1a = first
    nb, kb, g0b, g1b = second
    return (
        na + nb,
        kb @ ka,
        (DECAY ** nb) * g0a + g0b @ ka,
        (DECAY ** nb) * g1a + g1b @ ka,
    )


def sequential_steps(
    steps: list[tuple[int, np.ndarray]], z: np.ndarray, c0: np.ndarray, c1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    current = z.copy()
    zero = c0.copy()
    one = c1.copy()
    for bit, transform in steps:
        zero *= DECAY
        one *= DECAY
        if bit == 0:
            zero += current
        else:
            one += current
        current = transform @ current
    return current, zero, one


def composition_audit(model: BITPS, programs: list[Program]) -> dict[str, Any]:
    vectors = model.prefix_vectors.detach().cpu().numpy()
    rng = np.random.default_rng(stable_seed("compose"))
    maximum_summary_error = 0.0
    maximum_apply_error = 0.0
    checks = 0
    for trial in range(24):
        program = programs[trial % len(programs)]
        steps = choice_steps(program, vectors)
        if len(steps) < 2:
            continue
        split = 1 + trial % (len(steps) - 1)
        full = summarize_steps(steps)
        composed = compose_summaries(summarize_steps(steps[:split]), summarize_steps(steps[split:]))
        maximum_summary_error = max(
            maximum_summary_error,
            float(np.max(np.abs(full[1] - composed[1]))),
            float(np.max(np.abs(full[2] - composed[2]))),
            float(np.max(np.abs(full[3] - composed[3]))),
        )
        joint = ADDRESS_WIDTH * PREFIX_WIDTH
        z = rng.normal(size=joint)
        c0 = rng.normal(size=joint)
        c1 = rng.normal(size=joint)
        sequential = sequential_steps(steps, z, c0, c1)
        n, k, g0, g1 = composed
        applied = (k @ z, (DECAY ** n) * c0 + g0 @ z, (DECAY ** n) * c1 + g1 @ z)
        maximum_apply_error = max(
            maximum_apply_error,
            *(float(np.max(np.abs(a - b))) for a, b in zip(sequential, applied)),
        )
        checks += 1
    return {
        "checks": checks,
        "maximum_summary_error": maximum_summary_error,
        "maximum_apply_error": maximum_apply_error,
        "maximum_error": max(maximum_summary_error, maximum_apply_error),
    }


@torch.no_grad()
def legal_mass_audit(
    model: BITPS,
    grammar: g401.LegalGrammar,
    cue_programs: list[Program],
    value_programs: list[Program],
    test: Episodes,
    cue_arrays: dict[str, torch.Tensor],
    value_arrays: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    cues, values, query_slots = tensor_batch(test, np.asarray([0]), device)
    cue_state = model.cue_states(cue_arrays)
    c0, c1 = model.build_memory(cue_state, cues, values, value_arrays)
    address = cue_state[cues[0, query_slots[0]]]
    metric = F.softplus(model.metric_raw) + 1.0e-4
    metric = metric / metric.mean()
    beta = model.log_beta.exp().clamp(1.0e-3, 100.0)

    edge_event: dict[tuple[int, int], int] = {}
    all_programs: list[Program] = []
    for index in range(g714.LEGAL_HANGUL):
        all_programs.append(build_program(chr(0xAC00 + index), grammar))
    for special in range(1, g714.LEGAL_SPECIALS + 1):
        text = "0" + g713.int_to_bits(special, 4)
        choices, nodes = grammar.choices_for_word(int(text, 2), len(text))
        phases = phase_ids(text)
        bits = tuple(int(value) for value in text)
        all_programs.append(Program(
            character=f"SPECIAL_{special}", bits=bits,
            events=tuple(phase * 2 + bit for phase, bit in zip(phases, bits)),
            choices=tuple(bool(value) for value in choices), nodes=tuple(int(value) for value in nodes),
        ))
    for program in all_programs:
        for node, bit, event in zip(program.nodes, program.bits, program.events):
            key = (node, bit)
            previous = edge_event.get(key)
            if previous is not None and previous != event:
                raise RuntimeError("shared legal edge received inconsistent phase")
            edge_event[key] = event

    start = F.normalize(model.prefix_start, dim=0)
    stack: list[tuple[int, torch.Tensor, float]] = [(0, start, 1.0)]
    leaf_mass = 0.0
    leaves = 0
    maximum_local_error = 0.0
    while stack:
        node, prefix, mass = stack.pop()
        terminal = grammar.terminal[node]
        child0 = grammar.child0[node]
        child1 = grammar.child1[node]
        if terminal >= 0:
            if child0 >= 0 or child1 >= 0:
                raise RuntimeError("terminal legal node had child")
            leaf_mass += mass
            leaves += 1
            continue
        children = [(0, child0), (1, child1)]
        available = [(bit, child) for bit, child in children if child >= 0]
        if not available:
            raise RuntimeError("nonterminal legal node had no child")
        probabilities: dict[int, float]
        if len(available) == 1:
            probabilities = {available[0][0]: 1.0}
        else:
            z = model.joint(prefix.unsqueeze(0), address.unsqueeze(0))[0] * metric
            scores = torch.stack(((z * c0[0]).sum(), (z * c1[0]).sum()))
            probability = F.softmax(scores * (beta / math.sqrt(model.joint_width)), dim=0)
            probabilities = {0: float(probability[0].cpu()), 1: float(probability[1].cpu())}
            maximum_local_error = max(maximum_local_error, abs(sum(probabilities.values()) - 1.0))
        for bit, child in available:
            event = edge_event[(node, bit)]
            updated = reflect(prefix.unsqueeze(0), model.prefix_vectors[event].unsqueeze(0))[0]
            stack.append((child, updated, mass * probabilities[bit]))
    return {
        "legal_leaves": leaves,
        "expected_legal_leaves": g714.LEGAL_HANGUL + g714.LEGAL_SPECIALS,
        "leaf_probability_mass": leaf_mass,
        "mass_error": abs(leaf_mass - 1.0),
        "maximum_local_normalization_error": maximum_local_error,
        "edge_events": len(edge_event),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    torch.manual_seed(SEED)
    np.random.seed(SEED % (2**32))
    device = torch.device(args.device)
    grammar = g401.LegalGrammar([f"SPECIAL_{index}" for index in range(1, g714.LEGAL_SPECIALS + 1)])
    cue_programs, value_programs, pool_audit = select_pools(grammar)
    train = make_episodes(TRAIN_EPISODES, "train")
    test = make_episodes(TEST_EPISODES, "test")
    data_audit = episode_audit(train, test)
    cue_arrays = padded_program_arrays(cue_programs, device)
    value_arrays = padded_program_arrays(value_programs, device)

    model = BITPS().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1.0e-4)
    step0 = evaluate(model, test, cue_arrays, value_arrays, device, "ALIGNED")
    schedule_rng = np.random.default_rng(stable_seed("schedule"))
    history: list[dict[str, float | int]] = []
    gradients_finite = True
    optimizer_steps = 0
    for step in range(1, STEPS + 1):
        indices = schedule_rng.choice(TRAIN_EPISODES, size=BATCH, replace=False)
        cues, values, query_slots = tensor_batch(train, indices, device)
        model.train()
        cue_state = model.cue_states(cue_arrays)
        c0, c1 = model.build_memory(cue_state, cues, values, value_arrays)
        metrics = model.query(cue_state, cues, values, query_slots, c0, c1, value_arrays)
        optimizer.zero_grad(set_to_none=True)
        metrics["loss_nats"].backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        if not bool(torch.isfinite(gradient)):
            gradients_finite = False
            break
        optimizer.step()
        optimizer_steps += 1
        if step in {1, 25, 50, 100, 200, STEPS}:
            history.append({
                "step": step,
                "train_loss_bits_per_choice": float(metrics["loss_bits"].detach().cpu()),
                "train_bit_accuracy": float(metrics["bit_accuracy"].detach().cpu()),
                "train_exact_character_accuracy": float(metrics["character_accuracy"].detach().cpu()),
                "gradient_norm": float(gradient.detach().cpu()),
                "beta": float(model.log_beta.exp().detach().cpu()),
            })

    arms = {
        mode: evaluate(model, test, cue_arrays, value_arrays, device, mode)
        for mode in (
            "ALIGNED", "ADDRESS_PERMUTE", "CONTENT_PERMUTE",
            "PREFIX_CONSTANT", "QUERY_REMOVE", "RESET",
        )
    }
    composition = composition_audit(model, value_programs)
    legal = legal_mass_audit(
        model, grammar, cue_programs, value_programs, test,
        cue_arrays, value_arrays, device,
    )
    aligned = arms["ALIGNED"]
    ablation_drops = {
        name: aligned["exact_character_accuracy"] - row["exact_character_accuracy"]
        for name, row in arms.items() if name != "ALIGNED"
    }
    gates = {
        "composition_error_le_1e_9": composition["maximum_error"] <= 1.0e-9,
        "legal_mass_error_le_1e_8": legal["mass_error"] <= 1.0e-8,
        "optimizer_steps_exact": optimizer_steps == STEPS,
        "gradients_finite": gradients_finite,
        "test_loss_improvement_ge_0_20": (
            step0["loss_bits_per_choice"] - aligned["loss_bits_per_choice"] >= 0.20
        ),
        "aligned_character_accuracy_ge_0_90": aligned["exact_character_accuracy"] >= 0.90,
        "all_ablation_drops_ge_0_50": all(value >= 0.50 for value in ablation_drops.values()),
        "prefix_read_difference_ge_0_90": aligned["prefix_read_difference_rate"] >= 0.90,
        "train_test_hashes_different": data_audit["hashes_different"],
        "cue_value_generation_independent": data_audit["all_pairs_unique_within_episode"],
        "pools_disjoint": pool_audit["disjoint"],
        "all_finite": bool(all(
            math.isfinite(float(value))
            for row in arms.values()
            for value in row.values()
        )),
    }
    verdict = "PASS_BITPS_MECHANISM_ONLY" if all(gates.values()) else "FAIL_BITPS_MECHANISM_CLOSE_FAMILY"
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "claim_boundary": "synthetic latent-layout mechanism only; no natural LM, ownership, or scaling claim",
        "configuration": {
            "seed": SEED,
            "cue_pool": CUE_POOL,
            "value_pool": VALUE_POOL,
            "pairs_per_episode": PAIRS,
            "train_episodes": TRAIN_EPISODES,
            "test_episodes": TEST_EPISODES,
            "address_width": ADDRESS_WIDTH,
            "prefix_width": PREFIX_WIDTH,
            "joint_width": ADDRESS_WIDTH * PREFIX_WIDTH,
            "batch": BATCH,
            "steps": STEPS,
            "learning_rate": LEARNING_RATE,
            "optimizer": "AdamW",
            "decay_for_composition_audit": DECAY,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "pool_audit": pool_audit,
        "data_audit": data_audit,
        "step0": step0,
        "history": history,
        "arms": arms,
        "ablation_exact_character_accuracy_drops": ablation_drops,
        "composition_audit": composition,
        "legal_output_audit": legal,
        "optimizer_steps": optimizer_steps,
        "gradients_finite": gradients_finite,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "gates": gates,
        "provenance": {
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "contract_sha256": sha256_file(CONTRACT),
            "reduction_sha256": sha256_file(REDUCTION),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "verdict": verdict,
        "step0_loss": step0["loss_bits_per_choice"],
        "aligned": aligned,
        "ablation_drops": ablation_drops,
        "composition_error": composition["maximum_error"],
        "legal_mass_error": legal["mass_error"],
        "gates": gates,
        "output": str(output),
    }, ensure_ascii=False, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = run(args)
    return 0 if result["verdict"].startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())

