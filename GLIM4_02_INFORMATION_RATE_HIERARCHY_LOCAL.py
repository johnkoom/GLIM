#!/usr/bin/env python3
"""Sealed GLIM4-02 GIRH compute-architecture gate.

Every canonical GLIM bit is consumed by a cheap local recurrence.  The matched
RAW arm updates the expensive recurrence at every bit, while GIRH updates it
only at causal information-rate patch boundaries.  This is not a new semantic
brain claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_PREDICTIVE_ERROR_CLOCK_GATE as pec


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
CONTRACT = ROOT / "GLIM4_02_INFORMATION_RATE_HIERARCHY_ONE_GATE_CONTRACT_2026-08-27.md"
DEFAULT_RESULT = ROOT / "GLIM4_02_GIRH_ONE_GATE_RESULT_2026-08-27.json"
DEFAULT_MODEL = ROOT / "GLIM4_02_GIRH_ONE_GATE_MODELS_2026-08-27.pt"

SCHEMA = "GLIM4_02_GIRH_ONE_GATE_V1"
SEED = 40_202_827
PHASES = 63
LEGAL_CODES = 4
INFO_BUDGET_BITS = 8.0
MAX_PATCH_CHARS = 64
PROBABILITY_FLOOR = 1.0e-7


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def state_dict_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def save_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def code_bits(code: int, length: int) -> list[int]:
    return [(code >> shift) & 1 for shift in range(length - 1, -1, -1)]


def build_codeword_trie(
    codes: np.ndarray,
    lengths: np.ndarray,
    phases: np.ndarray,
) -> dict[str, Any]:
    children: list[list[int]] = [[-1, -1]]
    node_phase: list[int] = [255]
    leaf_token: list[int] = [-1]
    depth: list[int] = [0]

    for token in range(len(codes)):
        node = 0
        bits = code_bits(int(codes[token]), int(lengths[token]))
        for position, bit in enumerate(bits):
            if leaf_token[node] != -1:
                raise RuntimeError("codeword prefix collision")
            phase = int(phases[token, position])
            if node_phase[node] == 255:
                node_phase[node] = phase
            elif node_phase[node] != phase:
                raise RuntimeError("phase is not determined by legal prefix")
            child = children[node][bit]
            if child == -1:
                child = len(children)
                children[node][bit] = child
                children.append([-1, -1])
                node_phase.append(255)
                leaf_token.append(-1)
                depth.append(depth[node] + 1)
            node = child
        if leaf_token[node] != -1 or children[node] != [-1, -1]:
            raise RuntimeError("duplicate or non-prefix-free codeword")
        leaf_token[node] = token

    children_array = np.asarray(children, dtype=np.int64)
    phase_array = np.asarray(node_phase, dtype=np.uint8)
    leaf_array = np.asarray(leaf_token, dtype=np.int64)
    depth_array = np.asarray(depth, dtype=np.int16)
    legal_table = np.zeros((len(codes), int(lengths.max())), dtype=np.uint8)

    for token in range(len(codes)):
        node = 0
        for position, bit in enumerate(code_bits(int(codes[token]), int(lengths[token]))):
            mask = (1 if children[node][0] >= 0 else 0) | (2 if children[node][1] >= 0 else 0)
            if mask == 0:
                raise RuntimeError("internal trie node has no child")
            legal_table[token, position] = np.uint8(mask)
            node = children[node][bit]
        if leaf_token[node] != token:
            raise RuntimeError("trie roundtrip mismatch")

    internal = leaf_array < 0
    if np.any(phase_array[internal] == 255):
        raise RuntimeError("internal trie node missing phase")
    return {
        "children": children_array,
        "node_phase": phase_array,
        "leaf_token": leaf_array,
        "depth": depth_array,
        "legal_table": legal_table,
        "nodes": int(len(children_array)),
        "leaves": int(np.count_nonzero(leaf_array >= 0)),
        "maximum_depth": int(depth_array.max()),
        "prefix_free": True,
    }


@njit
def extract_stream(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases: np.ndarray,
    legal_table: np.ndarray,
    hard_reset_tokens: np.ndarray,
    base_zero: np.ndarray,
    base_one: np.ndarray,
    base_stats: np.ndarray,
    information_budget: float,
    max_patch_chars: int,
) -> tuple[np.ndarray, ...]:
    total = 0
    for token in ids:
        total += int(lengths[int(token)])

    bits = np.empty(total, dtype=np.uint8)
    phase_out = np.empty(total, dtype=np.uint8)
    legal_out = np.empty(total, dtype=np.uint8)
    char_end = np.zeros(total, dtype=np.uint8)
    boundary = np.zeros(total, dtype=np.uint8)
    surprise = np.zeros(total, dtype=np.float32)

    rolling = np.uint64(0)
    rolling_mask = np.uint64((1 << pec.BASE_ORDER) - 1)
    seen = 0
    cursor = 0
    information = 0.0
    patch_chars = 0

    for token_value in ids:
        token = int(token_value)
        code = codes[token]
        length = int(lengths[token])
        for position in range(length):
            shift = length - 1 - position
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            phase = int(phases[token, position])
            legal = int(legal_table[token, position])
            probability_one = pec.base_probability(
                rolling, seen, base_zero, base_one, base_stats,
            )
            bit_surprise = 0.0
            if legal == 3:
                probability = probability_one if bit == 1 else 1.0 - probability_one
                if probability < PROBABILITY_FLOOR:
                    probability = PROBABILITY_FLOOR
                if probability > 1.0 - PROBABILITY_FLOOR:
                    probability = 1.0 - PROBABILITY_FLOOR
                bit_surprise = -math.log(probability) / math.log(2.0)
                information += bit_surprise

            bits[cursor] = np.uint8(bit)
            phase_out[cursor] = np.uint8(phase)
            legal_out[cursor] = np.uint8(legal)
            surprise[cursor] = np.float32(bit_surprise)

            is_end = position == length - 1
            if is_end:
                char_end[cursor] = np.uint8(1)
                patch_chars += 1
                if (
                    information >= information_budget
                    or patch_chars >= max_patch_chars
                    or hard_reset_tokens[token] == 1
                ):
                    boundary[cursor] = np.uint8(1)
                    information = 0.0
                    patch_chars = 0

            rolling = ((rolling << np.uint64(1)) | np.uint64(bit)) & rolling_mask
            seen += 1
            cursor += 1

    if total > 0:
        boundary[total - 1] = np.uint8(1)
    return bits, phase_out, legal_out, char_end, boundary, surprise


def stream_audit(records: tuple[np.ndarray, ...], ids: np.ndarray, lengths: np.ndarray) -> dict[str, Any]:
    bits, phases, legal, char_end, boundary, surprise = records
    expected_bits = int(lengths[ids].astype(np.int64).sum())
    legal_mismatches = int(
        np.count_nonzero((legal == 0) | ((legal == 1) & (bits != 0)) | ((legal == 2) & (bits != 1)))
    )
    boundary_off_character = int(np.count_nonzero((boundary == 1) & (char_end == 0)))
    return {
        "bits": int(len(bits)),
        "expected_bits": expected_bits,
        "characters": int(np.count_nonzero(char_end)),
        "expected_characters": int(len(ids)),
        "branching_bits": int(np.count_nonzero(legal == 3)),
        "forced_bits": int(np.count_nonzero((legal == 1) | (legal == 2))),
        "boundaries": int(np.count_nonzero(boundary)),
        "boundary_ratio_per_bit": float(np.count_nonzero(boundary) / max(len(bits), 1)),
        "mean_branch_surprise_bits": float(surprise[legal == 3].mean()) if np.any(legal == 3) else 0.0,
        "legal_transition_mismatches": legal_mismatches,
        "boundary_off_character": boundary_off_character,
        "bit_count_mismatch": int(len(bits) != expected_bits),
        "character_count_mismatch": int(np.count_nonzero(char_end) != len(ids)),
        "bits_sha256": array_sha256(bits),
        "boundary_sha256": array_sha256(boundary),
    }


def load_data(args: argparse.Namespace) -> dict[str, Any]:
    with np.load(args.cache, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_validation = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    train_start = args.base_train_chars
    train_stop = train_start + args.train_chars
    if train_stop > len(all_train) or args.test_chars > len(all_validation):
        raise ValueError("requested split exceeds cache")

    base_ids = all_train[: args.base_train_chars]
    train_ids = all_train[train_start:train_stop]
    test_ids = all_validation[: args.test_chars]
    codes, lengths, code_audit = g713.true_codewords(chars)
    phases, phase_audit = pec.phase_table(codes, lengths)
    if code_audit["roundtrip_failures"] or phase_audit["parse_failures"]:
        raise RuntimeError({"code": code_audit, "phase": phase_audit})
    trie = build_codeword_trie(codes, lengths, phases)
    hard_reset_tokens = np.asarray([character in ("\n", "\r") for character in chars], dtype=np.uint8)
    base_zero, base_one, base_stats = pec.train_base(base_ids, codes, lengths)
    train_records = extract_stream(
        train_ids, codes, lengths, phases, trie["legal_table"], hard_reset_tokens,
        base_zero, base_one, base_stats, INFO_BUDGET_BITS, MAX_PATCH_CHARS,
    )
    test_records = extract_stream(
        test_ids, codes, lengths, phases, trie["legal_table"], hard_reset_tokens,
        base_zero, base_one, base_stats, INFO_BUDGET_BITS, MAX_PATCH_CHARS,
    )
    train_audit = stream_audit(train_records, train_ids, lengths)
    test_audit = stream_audit(test_records, test_ids, lengths)
    return {
        "train_records": train_records,
        "test_records": test_records,
        "trie": trie,
        "chars": chars,
        "audit": {
            "code": code_audit,
            "phase": phase_audit,
            "train": train_audit,
            "test": test_audit,
            "base_ids_sha256": array_sha256(base_ids),
            "train_ids_sha256": array_sha256(train_ids),
            "test_ids_sha256": array_sha256(test_ids),
        },
    }


class MultiRateBitBrain(nn.Module):
    def __init__(self, local_hidden: int, global_hidden: int, head_hidden: int) -> None:
        super().__init__()
        self.local_hidden = int(local_hidden)
        self.global_hidden = int(global_hidden)
        self.bit = nn.Embedding(2, 4)
        self.phase = nn.Embedding(PHASES, 12)
        self.legal = nn.Embedding(LEGAL_CODES, 4)
        self.input = nn.Sequential(nn.Linear(20, local_hidden), nn.SiLU())
        self.local = nn.GRU(local_hidden, local_hidden, batch_first=True)
        self.global_recurrence = nn.GRU(local_hidden, global_hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(local_hidden + global_hidden + 12 + 4, head_hidden),
            nn.SiLU(),
            nn.Linear(head_hidden, 1),
        )

    def encode(self, bits: torch.Tensor, phases: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        joined = torch.cat((self.bit(bits), self.phase(phases), self.legal(legal)), dim=-1)
        return self.input(joined)

    def logits_from_states(
        self,
        local_state: torch.Tensor,
        global_state: torch.Tensor,
        next_phase: torch.Tensor,
        next_legal: torch.Tensor,
    ) -> torch.Tensor:
        joined = torch.cat(
            (local_state, global_state, self.phase(next_phase), self.legal(next_legal)), dim=-1,
        )
        return self.head(joined).squeeze(-1)

    def sparse_global(
        self,
        local_sequence: torch.Tensor,
        update_mask: torch.Tensor,
        global_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        batch, steps, _ = local_sequence.shape
        counts = update_mask.long().sum(dim=1)
        active = torch.nonzero(counts > 0, as_tuple=False).flatten()
        previous = global_state.squeeze(0)
        if active.numel() == 0:
            held = previous.unsqueeze(1).expand(batch, steps, self.global_hidden)
            return held, global_state, 0

        maximum = int(counts.max().detach().cpu())
        messages = local_sequence.new_zeros((batch, maximum, self.local_hidden))
        positions = torch.nonzero(update_mask, as_tuple=False)
        ranks = torch.cumsum(update_mask.long(), dim=1)[positions[:, 0], positions[:, 1]] - 1
        messages[positions[:, 0], ranks] = local_sequence[positions[:, 0], positions[:, 1]]
        active_messages = messages.index_select(0, active)
        active_lengths = counts.index_select(0, active).detach().cpu()
        packed = pack_padded_sequence(
            active_messages, active_lengths, batch_first=True, enforce_sorted=False,
        )
        packed_output, active_next = self.global_recurrence(
            packed, global_state.index_select(1, active),
        )
        active_output, _ = pad_packed_sequence(
            packed_output, batch_first=True, total_length=maximum,
        )
        event_states = local_sequence.new_zeros((batch, maximum, self.global_hidden))
        event_states = event_states.index_copy(0, active, active_output)
        state_bank = torch.cat((previous.unsqueeze(1), event_states), dim=1)
        event_index = torch.cumsum(update_mask.long(), dim=1)
        global_sequence = torch.gather(
            state_bank, 1, event_index.unsqueeze(-1).expand(-1, -1, self.global_hidden),
        )
        next_global = previous.index_copy(0, active, active_next.squeeze(0)).unsqueeze(0)
        return global_sequence, next_global, int(counts.sum().detach().cpu())

    def forward(
        self,
        bits: torch.Tensor,
        phases: torch.Tensor,
        legal: torch.Tensor,
        next_phases: torch.Tensor,
        next_legal: torch.Tensor,
        update_mask: torch.Tensor,
        mode: str,
        local_state: torch.Tensor | None = None,
        global_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        batch, steps = bits.shape
        if global_state is None:
            global_state = torch.zeros(
                1, batch, self.global_hidden, device=bits.device, dtype=self.bit.weight.dtype,
            )
        encoded = self.encode(bits, phases, legal)
        local_sequence, next_local = self.local(encoded, local_state)
        if mode == "RAW_EVERY_BIT":
            global_sequence, next_global = self.global_recurrence(local_sequence, global_state)
            updates = batch * steps
        elif mode == "GIRH_INFO_PATCH":
            global_sequence, next_global, updates = self.sparse_global(
                local_sequence, update_mask, global_state,
            )
        elif mode == "LOCAL_ONLY":
            global_sequence = global_state.squeeze(0).unsqueeze(1).expand(
                batch, steps, self.global_hidden,
            )
            next_global = global_state
            updates = 0
        else:
            raise ValueError(mode)
        logits = self.logits_from_states(local_sequence, global_sequence, next_phases, next_legal)
        return logits, next_local, next_global, updates


def make_matrices(records: tuple[np.ndarray, ...], batch: int) -> dict[str, Any]:
    bits, phases, legal, char_end, boundary, _ = records
    examples = len(bits) - 1
    stream_length = examples // batch
    if stream_length < 2:
        raise ValueError("stream shorter than batch")
    used = stream_length * batch

    def matrix(values: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(values[:used].reshape(batch, stream_length))

    return {
        "bits": matrix(bits[:-1]),
        "phases": matrix(phases[:-1]),
        "legal": matrix(legal[:-1]),
        "next_bits": matrix(bits[1:]),
        "next_phases": matrix(phases[1:]),
        "next_legal": matrix(legal[1:]),
        "next_char_end": matrix(char_end[1:]),
        "boundary": matrix(boundary[:-1]),
        "used": int(used),
        "dropped": int(examples - used),
        "characters": int(np.count_nonzero(matrix(char_end[1:]))),
        "stream_length": int(stream_length),
    }


def tensor_slice(array: np.ndarray, start: int, stop: int, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(array[:, start:stop].astype(np.int64, copy=False)).to(
        device=device, non_blocking=True,
    )


def run_epoch(
    model: MultiRateBitBrain,
    matrices: dict[str, Any],
    mode: str,
    device: torch.device,
    sequence: int,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, Any]:
    local_state: torch.Tensor | None = None
    global_state: torch.Tensor | None = None
    loss_sum_nats = 0.0
    branching_choices = 0
    characters = 0
    global_updates = 0
    optimizer_steps = 0
    started = time.perf_counter()
    model.train(optimizer is not None)

    for start in range(0, matrices["stream_length"], sequence):
        stop = min(start + sequence, matrices["stream_length"])
        bits = tensor_slice(matrices["bits"], start, stop, device)
        phases = tensor_slice(matrices["phases"], start, stop, device)
        legal = tensor_slice(matrices["legal"], start, stop, device)
        targets = tensor_slice(matrices["next_bits"], start, stop, device)
        next_phases = tensor_slice(matrices["next_phases"], start, stop, device)
        next_legal = tensor_slice(matrices["next_legal"], start, stop, device)
        update_mask = tensor_slice(matrices["boundary"], start, stop, device).bool()
        char_ends = tensor_slice(matrices["next_char_end"], start, stop, device)
        branching = next_legal == 3
        forced_bad = ((next_legal == 1) & (targets != 0)) | ((next_legal == 2) & (targets != 1))
        if torch.any(forced_bad) or torch.any(next_legal == 0):
            raise RuntimeError("illegal training target")

        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        logits, local_state, global_state, updates = model(
            bits, phases, legal, next_phases, next_legal, update_mask, mode,
            local_state, global_state,
        )
        losses = F.binary_cross_entropy_with_logits(
            logits.float(), targets.float(), reduction="none",
        ) * branching.float()
        divisor = branching.sum().clamp_min(1)
        loss = losses.sum() / divisor
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite {mode} loss")
        if optimizer is not None:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer_steps += 1
        loss_sum_nats += float(losses.detach().double().sum().cpu())
        branching_choices += int(branching.sum().detach().cpu())
        characters += int(char_ends.sum().detach().cpu())
        global_updates += updates
        local_state = local_state.detach()
        global_state = global_state.detach()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    return {
        "loss_sum_nats": loss_sum_nats,
        "branching_choices": branching_choices,
        "characters": characters,
        "bits": int(matrices["used"]),
        "global_updates": int(global_updates),
        "optimizer_steps": optimizer_steps,
        "elapsed_seconds": elapsed,
        "bpc": float(loss_sum_nats / math.log(2.0) / max(characters, 1)),
    }


def train_model(
    model: MultiRateBitBrain,
    matrices: dict[str, Any],
    mode: str,
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, Any]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    history: list[dict[str, Any]] = []
    for epoch in range(args.epochs):
        row = run_epoch(model, matrices, mode, device, args.sequence, optimizer)
        row["epoch"] = epoch + 1
        history.append(row)
        print(
            f"[GIRH-{mode}] epoch={epoch + 1} bpc={row['bpc']:.6f} "
            f"updates={row['global_updates']:,} seconds={row['elapsed_seconds']:.3f}",
            flush=True,
        )
    return history


def model_finite(model: nn.Module) -> bool:
    return all(torch.isfinite(parameter.detach()).all().item() for parameter in model.parameters())


def benchmark_model(
    model: MultiRateBitBrain,
    matrices: dict[str, Any],
    mode: str,
    device: torch.device,
    steps: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    stop = min(steps, int(matrices["stream_length"]))
    bits = tensor_slice(matrices["bits"], 0, stop, device)
    phases = tensor_slice(matrices["phases"], 0, stop, device)
    legal = tensor_slice(matrices["legal"], 0, stop, device)
    next_phases = tensor_slice(matrices["next_phases"], 0, stop, device)
    next_legal = tensor_slice(matrices["next_legal"], 0, stop, device)
    update_mask = tensor_slice(matrices["boundary"], 0, stop, device).bool()
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            model(bits, phases, legal, next_phases, next_legal, update_mask, mode)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        updates = 0
        for _ in range(repeats):
            _, _, _, update_count = model(
                bits, phases, legal, next_phases, next_legal, update_mask, mode,
            )
            updates += update_count
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
    processed = int(bits.numel()) * repeats
    return {
        "batch": int(bits.shape[0]),
        "steps": int(bits.shape[1]),
        "repeats": repeats,
        "bits": processed,
        "global_updates": int(updates),
        "elapsed_seconds": elapsed,
        "bits_per_second": float(processed / elapsed),
    }


def legal_mass_audit(model: MultiRateBitBrain, trie: dict[str, Any]) -> dict[str, Any]:
    probe = copy.deepcopy(model).cpu().double().eval()
    children = trie["children"]
    node_phase = trie["node_phase"]
    leaf_token = trie["leaf_token"]
    depth = trie["depth"]
    nodes = len(children)
    local_states = torch.zeros(nodes, probe.local_hidden, dtype=torch.float64)
    masses = np.zeros(nodes, dtype=np.float64)
    masses[0] = 1.0
    global_zero = torch.zeros(nodes, probe.global_hidden, dtype=torch.float64)

    with torch.inference_mode():
        for level in range(int(depth.max())):
            parents = np.flatnonzero((depth == level) & (leaf_token < 0))
            if len(parents) == 0:
                continue
            parent_tensor = torch.from_numpy(parents.astype(np.int64, copy=False))
            phases = torch.from_numpy(node_phase[parents].astype(np.int64, copy=False))
            legal_values = np.asarray(
                [(1 if children[node, 0] >= 0 else 0) | (2 if children[node, 1] >= 0 else 0) for node in parents],
                dtype=np.int64,
            )
            legal_tensor = torch.from_numpy(legal_values)
            logits = probe.logits_from_states(
                local_states.index_select(0, parent_tensor),
                global_zero.index_select(0, parent_tensor),
                phases,
                legal_tensor,
            )
            probability_one = torch.sigmoid(logits).numpy()

            edge_parents: list[int] = []
            edge_children: list[int] = []
            edge_bits: list[int] = []
            edge_phases: list[int] = []
            edge_legal: list[int] = []
            for offset, parent in enumerate(parents):
                mask = int(legal_values[offset])
                for bit in (0, 1):
                    child = int(children[parent, bit])
                    if child < 0:
                        continue
                    if mask == 3:
                        edge_probability = probability_one[offset] if bit == 1 else 1.0 - probability_one[offset]
                    else:
                        edge_probability = 1.0
                    masses[child] = masses[parent] * edge_probability
                    edge_parents.append(int(parent))
                    edge_children.append(child)
                    edge_bits.append(bit)
                    edge_phases.append(int(node_phase[parent]))
                    edge_legal.append(mask)
            if edge_children:
                parent_indices = torch.tensor(edge_parents, dtype=torch.long)
                child_indices = torch.tensor(edge_children, dtype=torch.long)
                bits = torch.tensor(edge_bits, dtype=torch.long).unsqueeze(1)
                phases_in = torch.tensor(edge_phases, dtype=torch.long).unsqueeze(1)
                legal_in = torch.tensor(edge_legal, dtype=torch.long).unsqueeze(1)
                encoded = probe.encode(bits, phases_in, legal_in)
                _, child_state = probe.local(
                    encoded, local_states.index_select(0, parent_indices).unsqueeze(0),
                )
                local_states.index_copy_(0, child_indices, child_state.squeeze(0))

    leaf_mass = float(masses[leaf_token >= 0].sum(dtype=np.float64))
    return {
        "leaf_probability_mass": leaf_mass,
        "absolute_error": abs(leaf_mass - 1.0),
        "leaves_reached": int(np.count_nonzero(masses[leaf_token >= 0] > 0.0)),
        "expected_leaves": int(np.count_nonzero(leaf_token >= 0)),
    }


def self_test() -> None:
    model = MultiRateBitBrain(8, 16, 8)
    bits = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=torch.long)
    phases = torch.zeros_like(bits)
    legal = torch.full_like(bits, 3)
    mask = torch.tensor([[0, 1, 0, 1], [1, 0, 0, 1]], dtype=torch.bool)
    for mode in ("RAW_EVERY_BIT", "GIRH_INFO_PATCH", "LOCAL_ONLY"):
        logits, local_state, global_state, updates = model(
            bits, phases, legal, phases, legal, mask, mode,
        )
        if logits.shape != bits.shape or not torch.isfinite(logits).all():
            raise AssertionError(f"{mode} shape/finite failure")
        if local_state.shape != (1, 2, 8) or global_state.shape != (1, 2, 16):
            raise AssertionError(f"{mode} state shape failure")
        expected = 8 if mode == "RAW_EVERY_BIT" else (4 if mode == "GIRH_INFO_PATCH" else 0)
        if updates != expected:
            raise AssertionError(f"{mode} update count {updates} != {expected}")
    print("[GIRH-SELF-TEST] dense/sparse/held recurrence PASS", flush=True)


def run_experiment(args: argparse.Namespace) -> None:
    if args.output.exists() or args.model_output.exists():
        raise FileExistsError("refusing to overwrite result or checkpoint")
    if not CONTRACT.exists():
        raise FileNotFoundError(CONTRACT)
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(device)

    started = time.perf_counter()
    data = load_data(args)
    for split in ("train", "test"):
        audit = data["audit"][split]
        if any(
            audit[key] != 0
            for key in (
                "legal_transition_mismatches", "boundary_off_character",
                "bit_count_mismatch", "character_count_mismatch",
            )
        ):
            raise RuntimeError({split: audit})
    train_matrices = make_matrices(data["train_records"], args.batch)
    test_matrices = make_matrices(data["test_records"], args.batch)

    seed_everything(args.seed)
    initial = MultiRateBitBrain(args.local_hidden, args.global_hidden, args.head_hidden)
    initial_state = {key: value.detach().cpu().clone() for key, value in initial.state_dict().items()}
    initial_sha = state_dict_sha256(initial_state)
    raw = MultiRateBitBrain(args.local_hidden, args.global_hidden, args.head_hidden).to(device)
    girh = MultiRateBitBrain(args.local_hidden, args.global_hidden, args.head_hidden).to(device)
    raw.load_state_dict(initial_state, strict=True)
    girh.load_state_dict(initial_state, strict=True)
    raw_initial_sha = state_dict_sha256(raw.state_dict())
    girh_initial_sha = state_dict_sha256(girh.state_dict())
    raw_parameters = sum(parameter.numel() for parameter in raw.parameters())
    girh_parameters = sum(parameter.numel() for parameter in girh.parameters())

    raw_history = train_model(raw, train_matrices, "RAW_EVERY_BIT", args, device)
    girh_history = train_model(girh, train_matrices, "GIRH_INFO_PATCH", args, device)
    with torch.no_grad():
        raw_eval = run_epoch(raw, test_matrices, "RAW_EVERY_BIT", device, args.sequence, None)
        girh_eval = run_epoch(girh, test_matrices, "GIRH_INFO_PATCH", device, args.sequence, None)
        raw_local_only = run_epoch(raw, test_matrices, "LOCAL_ONLY", device, args.sequence, None)
        girh_local_only = run_epoch(girh, test_matrices, "LOCAL_ONLY", device, args.sequence, None)

    raw_benchmark = benchmark_model(
        raw, test_matrices, "RAW_EVERY_BIT", device,
        args.benchmark_steps, args.benchmark_warmup, args.benchmark_repeats,
    )
    girh_benchmark = benchmark_model(
        girh, test_matrices, "GIRH_INFO_PATCH", device,
        args.benchmark_steps, args.benchmark_warmup, args.benchmark_repeats,
    )
    raw_mass = legal_mass_audit(raw, data["trie"])
    girh_mass = legal_mass_audit(girh, data["trie"])

    checkpoint = {
        "schema": SCHEMA,
        "configuration": {
            "local_hidden": args.local_hidden,
            "global_hidden": args.global_hidden,
            "head_hidden": args.head_hidden,
            "seed": args.seed,
        },
        "initial_state_sha256": initial_sha,
        "raw_state_dict": raw.state_dict(),
        "girh_state_dict": girh.state_dict(),
    }
    torch.save(checkpoint, args.model_output)
    loaded = torch.load(args.model_output, map_location=device, weights_only=True)
    reloaded_raw = MultiRateBitBrain(args.local_hidden, args.global_hidden, args.head_hidden).to(device)
    reloaded_girh = MultiRateBitBrain(args.local_hidden, args.global_hidden, args.head_hidden).to(device)
    reloaded_raw.load_state_dict(loaded["raw_state_dict"], strict=True)
    reloaded_girh.load_state_dict(loaded["girh_state_dict"], strict=True)
    with torch.no_grad():
        raw_reload = run_epoch(
            reloaded_raw, test_matrices, "RAW_EVERY_BIT", device, args.sequence, None,
        )
        girh_reload = run_epoch(
            reloaded_girh, test_matrices, "GIRH_INFO_PATCH", device, args.sequence, None,
        )

    raw_bpc = float(raw_eval["bpc"])
    girh_bpc = float(girh_eval["bpc"])
    update_ratio = float(girh_eval["global_updates"] / max(raw_eval["global_updates"], 1))
    throughput_ratio = float(
        girh_benchmark["bits_per_second"] / max(raw_benchmark["bits_per_second"], 1.0)
    )
    reload_error = max(
        abs(float(raw_reload["bpc"]) - raw_bpc),
        abs(float(girh_reload["bpc"]) - girh_bpc),
    )
    legal_error = max(float(raw_mass["absolute_error"]), float(girh_mass["absolute_error"]))
    exact_stream = all(
        data["audit"][split][key] == 0
        for split in ("train", "test")
        for key in (
            "legal_transition_mismatches", "boundary_off_character",
            "bit_count_mismatch", "character_count_mismatch",
        )
    )
    all_finite = all(
        (
            model_finite(raw), model_finite(girh), math.isfinite(raw_bpc),
            math.isfinite(girh_bpc), math.isfinite(throughput_ratio),
        )
    )
    gates = {
        "girh_bpc_within_raw_plus_0_05": girh_bpc <= raw_bpc + 0.05,
        "girh_global_update_ratio_le_0_20": update_ratio <= 0.20,
        "warm_inference_throughput_ratio_ge_3": throughput_ratio >= 3.0,
        "legal_leaf_mass_error_le_1e_10": legal_error <= 1.0e-10,
        "parameter_count_equal": raw_parameters == girh_parameters,
        "initial_state_sha256_equal": raw_initial_sha == girh_initial_sha == initial_sha,
        "same_data_and_split": True,
        "strict_reload_bpc_error_le_1e_9": reload_error <= 1.0e-9,
        "all_finite": all_finite,
        "trie_prefix_free": bool(data["trie"]["prefix_free"]),
        "all_stream_bits_preserved_and_legal": exact_stream,
    }
    passed = all(gates.values())
    result = {
        "schema": SCHEMA,
        "label": args.label,
        "verdict": "PASS_GIRH_COMPUTE_GATE" if passed else "KILL_GIRH_COMPUTE_GATE",
        "claim_boundary": (
            "This gate tests a GLIM-native multirate execution architecture, not a new "
            "semantic brain and not Transformer superiority."
        ),
        "configuration": {
            "cache": str(args.cache),
            "base_train_chars": args.base_train_chars,
            "train_chars": args.train_chars,
            "test_chars": args.test_chars,
            "local_hidden": args.local_hidden,
            "global_hidden": args.global_hidden,
            "head_hidden": args.head_hidden,
            "epochs": args.epochs,
            "batch": args.batch,
            "sequence": args.sequence,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "information_budget_bits": INFO_BUDGET_BITS,
            "maximum_patch_characters": MAX_PATCH_CHARS,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "external_model_weight_embedding_teacher": False,
        },
        "metrics": {
            "raw_bpc": raw_bpc,
            "girh_bpc": girh_bpc,
            "girh_minus_raw_bpc": girh_bpc - raw_bpc,
            "raw_local_only_bpc": float(raw_local_only["bpc"]),
            "girh_local_only_bpc": float(girh_local_only["bpc"]),
            "raw_global_gain_vs_local_only_bpc": float(raw_local_only["bpc"] - raw_bpc),
            "girh_global_gain_vs_local_only_bpc": float(girh_local_only["bpc"] - girh_bpc),
            "raw_test_global_updates": int(raw_eval["global_updates"]),
            "girh_test_global_updates": int(girh_eval["global_updates"]),
            "girh_global_update_ratio": update_ratio,
            "raw_warm_bits_per_second": float(raw_benchmark["bits_per_second"]),
            "girh_warm_bits_per_second": float(girh_benchmark["bits_per_second"]),
            "warm_inference_throughput_ratio": throughput_ratio,
            "maximum_legal_leaf_mass_error": legal_error,
            "strict_reload_bpc_error": reload_error,
            "parameter_count": raw_parameters,
        },
        "gates": gates,
        "training": {"raw": raw_history, "girh": girh_history},
        "evaluation": {
            "raw": raw_eval,
            "girh": girh_eval,
            "raw_local_only": raw_local_only,
            "girh_local_only": girh_local_only,
            "raw_reload": raw_reload,
            "girh_reload": girh_reload,
        },
        "benchmark": {"raw": raw_benchmark, "girh": girh_benchmark},
        "legal_mass": {"raw": raw_mass, "girh": girh_mass},
        "data": {
            "audit": data["audit"],
            "trie": {
                "nodes": data["trie"]["nodes"],
                "leaves": data["trie"]["leaves"],
                "maximum_depth": data["trie"]["maximum_depth"],
                "prefix_free": data["trie"]["prefix_free"],
            },
            "train_matrix": {key: value for key, value in train_matrices.items() if not isinstance(value, np.ndarray)},
            "test_matrix": {key: value for key, value in test_matrices.items() if not isinstance(value, np.ndarray)},
        },
        "provenance": {
            "code_sha256": file_sha256(Path(__file__)),
            "contract_sha256": file_sha256(CONTRACT),
            "cache_sha256": file_sha256(args.cache),
            "checkpoint_sha256": file_sha256(args.model_output),
            "initial_state_sha256": initial_sha,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    save_json_once(args.output, result)
    print(
        f"[GIRH-RESULT] {result['verdict']} RAW={raw_bpc:.6f} GIRH={girh_bpc:.6f} "
        f"updates={update_ratio:.4f} speed={throughput_ratio:.3f}x legal={legal_error:.3e}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--base-train-chars", type=int, default=10_000_000)
    parser.add_argument("--train-chars", type=int, default=200_000)
    parser.add_argument("--test-chars", type=int, default=100_000)
    parser.add_argument("--local-hidden", type=int, default=32)
    parser.add_argument("--global-hidden", type=int, default=128)
    parser.add_argument("--head-hidden", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--sequence", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--benchmark-steps", type=int, default=1024)
    parser.add_argument("--benchmark-warmup", type=int, default=3)
    parser.add_argument("--benchmark-repeats", type=int, default=10)
    parser.add_argument("--label", default="FULL")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    self_test()
    if args.self_test:
        return
    run_experiment(args)


if __name__ == "__main__":
    main()

