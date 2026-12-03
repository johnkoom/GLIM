#!/usr/bin/env python3
"""One sealed natural-language gate for the PCBR live binding register."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM4_02_PCBR_SYNTHETIC_CAUSAL_GATE_LOCAL as pcbr


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "GLIM4_02_PCBR_NATURAL_WORDSTART_GATE_CONTRACT_2026-08-27.md"
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_02_PCBR_NATURAL_WORDSTART_GATE_RESULT_2026-08-27.json"
DEFAULT_CHECKPOINT = ROOT / "GLIM4_02_PCBR_NATURAL_WORDSTART_MODELS_2026-08-27.pt"
SCHEMA = "GLIM4_02_PCBR_NATURAL_WORDSTART_GATE_V1"

SEED = 4_020_828
TRAIN_CHARACTERS = 1_000_000
CALIBRATION_CHARACTERS = 100_000
TEST_CHARACTERS = 200_000
MAX_WORDS = 32
SURFACE_SLOTS = 5
LOCAL_SLOTS = 4
VALUE_SLOTS = 4
FRAME_BITS = 58
REGISTER_CELLS = 4
ADDRESS_FEATURES = pcbr.CANDIDATE_FEATURES
INPUT_BITS = LOCAL_SLOTS * FRAME_BITS + REGISTER_CELLS * VALUE_SLOTS * FRAME_BITS + REGISTER_CELLS
EPOCHS = 12
BATCH_SIZE = 128
LEARNING_RATE = 0.003
WEIGHT_DECAY = 1.0e-4
CLIP_NORM = 1.0
PAD_WORD = pcbr.LEGAL_HANGUL
RESET_CHARACTERS = frozenset((".", "!", "?", "\n"))
LN2 = math.log(2.0)

ARM_SPECS = (
    ("TRUE_PCBR", "TRUE", "PCBR"),
    ("TRUE_LOCAL", "TRUE", "LOCAL"),
    ("TRUE_FIFO", "TRUE", "FIFO"),
    ("SHUFFLE_PCBR", "SHUFFLE", "PCBR"),
    ("SHUFFLE_LOCAL", "SHUFFLE", "LOCAL"),
    ("TOKEN_PCBR", "TOKEN", "PCBR"),
    ("TOKEN_LOCAL", "TOKEN", "LOCAL"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    return pcbr.sha256_array(value)


def state_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def save_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_torch_once(path: Path, payload: Any) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def is_hangul(character: str) -> bool:
    return len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3


def syllable_id(character: str) -> int:
    return ord(character) - 0xAC00


@dataclass(frozen=True)
class WordChunks:
    surface: np.ndarray
    first: np.ndarray
    lengths: np.ndarray
    valid: np.ndarray
    character_count: int
    source_sha256: str
    sequence_count_before_chunking: int

    @property
    def target_count(self) -> int:
        return int(np.count_nonzero(self.valid[:, :-1] & self.valid[:, 1:]))


def extract_word_chunks(ids: np.ndarray, characters: list[str]) -> WordChunks:
    sequences: list[list[list[int]]] = []
    sentence: list[list[int]] = []
    word: list[int] = []

    def flush_word() -> None:
        nonlocal word
        if word:
            sentence.append(word)
            word = []

    def flush_sentence() -> None:
        nonlocal sentence
        flush_word()
        if len(sentence) >= 2:
            sequences.append(sentence)
        sentence = []

    for raw_identifier in ids:
        character = str(characters[int(raw_identifier)])
        if is_hangul(character):
            word.append(syllable_id(character))
        else:
            flush_word()
            if character in RESET_CHARACTERS:
                flush_sentence()
    flush_sentence()
    sequence_count = len(sequences)
    chunks: list[list[list[int]]] = []
    for active in sequences:
        for start in range(0, len(active), MAX_WORDS):
            chunk = active[start:start + MAX_WORDS]
            if len(chunk) >= 2:
                chunks.append(chunk)
    surface = np.full((len(chunks), MAX_WORDS, SURFACE_SLOTS), PAD_WORD, dtype=np.int32)
    first = np.full((len(chunks), MAX_WORDS), PAD_WORD, dtype=np.int32)
    lengths = np.zeros((len(chunks), MAX_WORDS), dtype=np.uint16)
    valid = np.zeros((len(chunks), MAX_WORDS), dtype=np.bool_)
    for row, chunk in enumerate(chunks):
        for column, active_word in enumerate(chunk):
            trimmed = active_word[-SURFACE_SLOTS:]
            surface[row, column, -len(trimmed):] = np.asarray(trimmed, dtype=np.int32)
            first[row, column] = active_word[0]
            lengths[row, column] = len(active_word)
            valid[row, column] = True
    digest_input = np.concatenate((
        surface.reshape(len(surface), -1),
        first,
        lengths.astype(np.int32),
        valid.astype(np.int32),
    ), axis=1)
    return WordChunks(
        surface=surface,
        first=first,
        lengths=lengths,
        valid=valid,
        character_count=len(ids),
        source_sha256=sha256_array(digest_input),
        sequence_count_before_chunking=sequence_count,
    )


@dataclass(frozen=True)
class EncodedChunks:
    surface: np.ndarray
    first: np.ndarray
    lengths: np.ndarray
    valid: np.ndarray
    character_count: int
    target_count: int


def encode_chunks(chunks: WordChunks, mapping: np.ndarray) -> EncodedChunks:
    extended = np.concatenate((mapping[:pcbr.LEGAL_HANGUL], np.asarray([PAD_WORD], dtype=np.int32)))
    return EncodedChunks(
        surface=extended[chunks.surface],
        first=extended[chunks.first],
        lengths=chunks.lengths,
        valid=chunks.valid,
        character_count=chunks.character_count,
        target_count=chunks.target_count,
    )


def make_epoch_orders(count: int) -> list[np.ndarray]:
    orders: list[np.ndarray] = []
    for epoch in range(EPOCHS):
        rng = np.random.default_rng(SEED + epoch * 104_729)
        orders.append(rng.permutation(count).astype(np.int64))
    return orders


class NaturalPCBR(nn.Module):
    def __init__(self, program: pcbr.Program, frame_table: np.ndarray) -> None:
        super().__init__()
        if INPUT_BITS != 1164:
            raise AssertionError(INPUT_BITS)
        padded_frames = np.concatenate((
            frame_table.astype(np.float32),
            np.zeros((1, FRAME_BITS), dtype=np.float32),
        ), axis=0)
        padded_q = np.concatenate((
            program.path_q[:pcbr.LEGAL_HANGUL].astype(np.int64),
            np.zeros((1, program.path_q.shape[1]), dtype=np.int64),
        ), axis=0)
        padded_b = np.concatenate((
            program.path_b[:pcbr.LEGAL_HANGUL].astype(np.float32),
            np.zeros((1, program.path_b.shape[1]), dtype=np.float32),
        ), axis=0)
        padded_length = np.concatenate((
            program.path_len[:pcbr.LEGAL_HANGUL].astype(np.int64),
            np.zeros(1, dtype=np.int64),
        ))
        self.register_buffer("frame_table", torch.from_numpy(padded_frames), persistent=False)
        self.register_buffer("path_q", torch.from_numpy(padded_q), persistent=False)
        self.register_buffer("path_b", torch.from_numpy(padded_b), persistent=False)
        self.register_buffer("path_len", torch.from_numpy(padded_length), persistent=False)
        self.register_buffer(
            "base_bias", torch.from_numpy(program.base_bias.astype(np.float32)), persistent=True,
        )
        self.address = nn.Linear(len(ADDRESS_FEATURES), REGISTER_CELLS)
        self.readout = nn.Linear(INPUT_BITS, len(program.choice_states))
        nn.init.normal_(self.address.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.address.bias)
        nn.init.normal_(self.readout.weight, mean=0.0, std=0.005)
        nn.init.zeros_(self.readout.bias)

    def _route(self, suffix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.address(suffix)
        soft = torch.softmax(raw, dim=-1)
        hard_index = raw.argmax(dim=-1)
        hard = F.one_hot(hard_index, REGISTER_CELLS).to(raw.dtype)
        route = hard + soft - soft.detach()
        return route, hard_index

    def forward_batch(
        self,
        surface: torch.Tensor,
        first: torch.Tensor,
        lengths: torch.Tensor,
        valid: torch.Tensor,
        state_mode: str,
        ablation: str = "NONE",
    ) -> dict[str, torch.Tensor]:
        batch, steps, slots = surface.shape
        if steps != MAX_WORDS or slots != SURFACE_SLOTS:
            raise AssertionError(surface.shape)
        frames = self.frame_table[surface]
        local = frames[:, :, -LOCAL_SLOTS:, :].reshape(batch, steps, LOCAL_SLOTS * FRAME_BITS)
        content = frames[:, :, :VALUE_SLOTS, :].reshape(batch, steps, VALUE_SLOTS * FRAME_BITS)
        suffix = frames[:, :, -1, list(ADDRESS_FEATURES)]
        if ablation == "POSTFIX_PERMUTE":
            suffix = torch.roll(suffix, shifts=1, dims=0)
        if ablation == "CONTENT_PERMUTE":
            content = torch.roll(content, shifts=1, dims=0)
        memory = torch.zeros(batch, REGISTER_CELLS, VALUE_SLOTS * FRAME_BITS, device=surface.device)
        occupancy = torch.zeros(batch, REGISTER_CELLS, device=surface.device)
        losses = torch.zeros(batch, steps - 1, device=surface.device)
        target_mask = torch.zeros(batch, steps - 1, dtype=torch.bool, device=surface.device)
        bit_counts = torch.zeros(batch, steps - 1, device=surface.device)
        address_counts = torch.zeros(REGISTER_CELLS, device=surface.device)
        commit_count = torch.zeros((), device=surface.device)
        older_cell_reads = torch.zeros((), device=surface.device)
        total_cell_reads = torch.zeros((), device=surface.device)
        ages = torch.full((batch, REGISTER_CELLS), -1, dtype=torch.int64, device=surface.device)
        for step in range(steps - 1):
            active = valid[:, step] & (lengths[:, step] >= 2)
            if ablation == "RESET_EACH_WORD":
                memory = torch.zeros_like(memory)
                occupancy = torch.zeros_like(occupancy)
                ages = torch.full_like(ages, -1)
            if state_mode == "FIFO":
                proposed_memory = torch.cat((content[:, step].unsqueeze(1), memory[:, :-1]), dim=1)
                proposed_occupancy = torch.cat((
                    torch.ones(batch, 1, device=surface.device), occupancy[:, :-1],
                ), dim=1)
                memory = torch.where(active[:, None, None], proposed_memory, memory)
                occupancy = torch.where(active[:, None], proposed_occupancy, occupancy)
                proposed_ages = torch.cat((
                    torch.full((batch, 1), step, dtype=torch.int64, device=surface.device),
                    ages[:, :-1],
                ), dim=1)
                ages = torch.where(active[:, None], proposed_ages, ages)
            else:
                route, hard_index = self._route(suffix[:, step])
                write = route * active.to(route.dtype).unsqueeze(1)
                memory = memory * (1.0 - write.unsqueeze(2)) + write.unsqueeze(2) * content[:, step].unsqueeze(1)
                occupancy = occupancy * (1.0 - write) + write
                hard_write = F.one_hot(hard_index, REGISTER_CELLS).to(torch.bool) & active.unsqueeze(1)
                ages = torch.where(
                    hard_write,
                    torch.full_like(ages, step),
                    ages,
                )
                address_counts.scatter_add_(
                    0, hard_index, active.to(address_counts.dtype),
                )
                commit_count += active.sum()
            read_memory = memory
            read_occupancy = occupancy
            if state_mode == "LOCAL" or ablation == "ZERO_MEMORY":
                read_memory = torch.zeros_like(memory)
                read_occupancy = torch.zeros_like(occupancy)
            feature = torch.cat((
                local[:, step], read_memory.reshape(batch, -1), read_occupancy,
            ), dim=1)
            logits = self.base_bias.unsqueeze(0) + self.readout(feature)
            target = first[:, step + 1]
            active_target = valid[:, step] & valid[:, step + 1]
            q = self.path_q[target]
            bits = self.path_b[target]
            path_length = self.path_len[target]
            positions = torch.arange(q.shape[1], device=surface.device).unsqueeze(0)
            path_valid = positions < path_length.unsqueeze(1)
            selected = logits.gather(1, q)
            event_loss = F.binary_cross_entropy_with_logits(selected, bits, reduction="none")
            row_loss = (event_loss * path_valid.to(event_loss.dtype)).sum(dim=1)
            losses[:, step] = row_loss * active_target.to(row_loss.dtype)
            target_mask[:, step] = active_target
            bit_counts[:, step] = path_valid.sum(dim=1) * active_target.to(row_loss.dtype)
            old = (ages >= 0) & ((step - ages) > 1)
            older_cell_reads += (old & active_target.unsqueeze(1)).sum()
            total_cell_reads += ((ages >= 0) & active_target.unsqueeze(1)).sum()
        return {
            "losses": losses,
            "target_mask": target_mask,
            "bit_counts": bit_counts,
            "address_counts": address_counts,
            "commit_count": commit_count,
            "older_cell_reads": older_cell_reads,
            "total_cell_reads": total_cell_reads,
        }


def batch_tensors(
    data: EncodedChunks, indices: np.ndarray, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(data.surface[indices].astype(np.int64, copy=False)).to(device),
        torch.from_numpy(data.first[indices].astype(np.int64, copy=False)).to(device),
        torch.from_numpy(data.lengths[indices].astype(np.int64, copy=False)).to(device),
        torch.from_numpy(data.valid[indices]).to(device),
    )


@torch.no_grad()
def evaluate(
    model: NaturalPCBR,
    data: EncodedChunks,
    state_mode: str,
    device: torch.device,
    ablation: str = "NONE",
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_targets = 0
    total_bits = 0.0
    address_counts = np.zeros(REGISTER_CELLS, dtype=np.float64)
    commit_count = 0.0
    older_reads = 0.0
    total_reads = 0.0
    block_losses: list[float] = []
    for start in range(0, len(data.surface), BATCH_SIZE):
        indices = np.arange(start, min(start + BATCH_SIZE, len(data.surface)), dtype=np.int64)
        tensors = batch_tensors(data, indices, device)
        output = model.forward_batch(*tensors, state_mode, ablation)
        batch_loss = float(output["losses"].sum().item())
        batch_targets = int(output["target_mask"].sum().item())
        total_loss += batch_loss
        total_targets += batch_targets
        total_bits += float(output["bit_counts"].sum().item())
        address_counts += output["address_counts"].detach().cpu().numpy()
        commit_count += float(output["commit_count"].item())
        older_reads += float(output["older_cell_reads"].item())
        total_reads += float(output["total_cell_reads"].item())
        if batch_targets:
            block_losses.append(batch_loss / batch_targets / LN2)
    bpc = total_loss / max(total_targets, 1) / LN2
    fractions = address_counts / max(commit_count, 1.0)
    return {
        "target_bpc": bpc,
        "targets": total_targets,
        "choice_bits": total_bits,
        "application_mass": total_targets / data.character_count,
        "address_counts": address_counts.tolist(),
        "address_fractions": fractions.tolist(),
        "commit_count": commit_count,
        "older_than_one_cell_read_fraction": older_reads / max(total_reads, 1.0),
        "block_bpc": block_losses,
        "finite": bool(math.isfinite(bpc) and np.isfinite(fractions).all()),
    }


def train_arm(
    arm_name: str,
    mapping_name: str,
    state_mode: str,
    mapping: np.ndarray,
    program: pcbr.Program,
    frames: np.ndarray,
    chunks: dict[str, WordChunks],
    base_state: dict[str, torch.Tensor],
    epoch_orders: list[np.ndarray],
    device_name: str,
) -> tuple[str, dict[str, Any], dict[str, torch.Tensor]]:
    device = torch.device(device_name)
    train_data = encode_chunks(chunks["train"], mapping)
    calibration_data = encode_chunks(chunks["calibration"], mapping)
    test_data = encode_chunks(chunks["test"], mapping)
    model = NaturalPCBR(program, frames).to(device)
    model.load_state_dict(base_state, strict=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
    )
    history: list[dict[str, Any]] = []
    best_bpc = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    started = time.perf_counter()
    for epoch, order in enumerate(epoch_orders, start=1):
        model.train()
        train_loss = 0.0
        train_bits = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            indices = order[start:start + BATCH_SIZE]
            tensors = batch_tensors(train_data, indices, device)
            optimizer.zero_grad(set_to_none=True)
            output = model.forward_batch(*tensors, state_mode)
            loss = output["losses"].sum() / output["bit_counts"].sum().clamp_min(1.0)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm_name} non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            optimizer.step()
            train_loss += float(output["losses"].sum().detach().item())
            train_bits += float(output["bit_counts"].sum().detach().item())
        calibration = evaluate(model, calibration_data, state_mode, device)
        history.append({
            "epoch": epoch,
            "train_choice_bit_bpc": train_loss / max(train_bits, 1.0) / LN2,
            "calibration_target_bpc": calibration["target_bpc"],
        })
        if calibration["target_bpc"] < best_bpc:
            best_bpc = calibration["target_bpc"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("no best state")
    model.load_state_dict(best_state, strict=True)
    test = evaluate(model, test_data, state_mode, device)
    result = {
        "arm": arm_name,
        "mapping": mapping_name,
        "state_mode": state_mode,
        "device": device_name,
        "best_epoch": best_epoch,
        "best_calibration_target_bpc": best_bpc,
        "test": {key: value for key, value in test.items() if key != "block_bpc"},
        "history": history,
        "state_sha256": state_sha256(best_state),
        "finite": test["finite"] and all(
            math.isfinite(row["train_choice_bit_bpc"])
            and math.isfinite(row["calibration_target_bpc"])
            for row in history
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return arm_name, result, best_state


def legal_mass_audit(
    model: NaturalPCBR,
    feature: torch.Tensor,
    program: pcbr.Program,
) -> float:
    model.eval()
    with torch.no_grad():
        logits = model.base_bias.double().unsqueeze(0) + model.readout(feature.float()).double()
        q = torch.from_numpy(program.path_q.astype(np.int64))
        b = torch.from_numpy(program.path_b.astype(np.float64))
        lengths = torch.from_numpy(program.path_len.astype(np.int64))
        selected = logits.cpu()[:, q]
        log_one = F.logsigmoid(selected)
        log_zero = F.logsigmoid(-selected)
        event_log = b.unsqueeze(0) * log_one + (1.0 - b.unsqueeze(0)) * log_zero
        position = torch.arange(q.shape[1]).view(1, 1, -1)
        valid = position < lengths.view(1, -1, 1)
        log_probability = (event_log * valid).sum(dim=2)
        mass = torch.exp(log_probability).sum(dim=1)
    return float(torch.max(torch.abs(mass - 1.0)).item())


def mapping_audit(mapping: np.ndarray, program: pcbr.Program) -> dict[str, Any]:
    return {
        "bijection": bool(len(np.unique(mapping)) == pcbr.LEGAL_WORDS),
        "hangul_fixed_points": int(np.count_nonzero(
            mapping[:pcbr.LEGAL_HANGUL] == np.arange(pcbr.LEGAL_HANGUL)
        )),
        "choice_length_mismatches": int(np.count_nonzero(
            program.path_len != program.path_len[mapping]
        )),
        "mapping_sha256": sha256_array(mapping),
    }


def paired_ci(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    standard_error = float(array.std(ddof=1) / math.sqrt(len(array))) if len(array) > 1 else 0.0
    return {
        "mean": mean,
        "ci95_low": mean - 1.96 * standard_error,
        "ci95_high": mean + 1.96 * standard_error,
        "blocks": int(len(array)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("AUDIT", "RUN"), required=True)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--devices", default="cuda:0,cuda:1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "RUN" and (args.output.exists() or args.checkpoint.exists()):
        raise FileExistsError("refusing to overwrite result or checkpoint")
    started = time.perf_counter()
    cache = np.load(args.cache, allow_pickle=True)
    train_ids = np.asarray(cache["train"][:TRAIN_CHARACTERS])
    validation = np.asarray(cache["val"][:CALIBRATION_CHARACTERS + TEST_CHARACTERS])
    calibration_ids = validation[:CALIBRATION_CHARACTERS]
    test_ids = validation[CALIBRATION_CHARACTERS:]
    characters = [str(value) for value in cache["chars"].tolist()]
    chunks = {
        "train": extract_word_chunks(train_ids, characters),
        "calibration": extract_word_chunks(calibration_ids, characters),
        "test": extract_word_chunks(test_ids, characters),
    }
    program = pcbr.compile_program()
    frames = pcbr.compile_frames(program)
    true_mapping = np.arange(pcbr.LEGAL_WORDS, dtype=np.int32)
    shuffle_mapping, shuffle_base_audit = pcbr.matched_derangement(program, SEED + 101)
    token_mapping, token_base_audit = pcbr.full_random_mapping(SEED + 211)
    mappings = {
        "TRUE": true_mapping,
        "SHUFFLE": shuffle_mapping,
        "TOKEN": token_mapping,
    }
    torch.manual_seed(SEED)
    base_model = NaturalPCBR(program, frames)
    base_state = copy.deepcopy(base_model.state_dict())
    initial_hash = state_sha256(base_state)
    parameter_count = sum(parameter.numel() for parameter in base_model.parameters())
    audit = {
        "schema": SCHEMA,
        "mode": "AUDIT",
        "configuration": {
            "train_characters": TRAIN_CHARACTERS,
            "calibration_characters": CALIBRATION_CHARACTERS,
            "test_characters": TEST_CHARACTERS,
            "max_words_per_chunk": MAX_WORDS,
            "surface_slots": SURFACE_SLOTS,
            "local_slots": LOCAL_SLOTS,
            "value_slots": VALUE_SLOTS,
            "frame_bits": FRAME_BITS,
            "register_cells": REGISTER_CELLS,
            "input_bits": INPUT_BITS,
            "address_input_bits": len(ADDRESS_FEATURES),
            "choice_states": len(program.choice_states),
            "parameters": parameter_count,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "clip_norm": CLIP_NORM,
        },
        "data": {
            name: {
                "chunks": len(value.surface),
                "sentences_before_chunking": value.sequence_count_before_chunking,
                "targets": value.target_count,
                "application_mass": value.target_count / value.character_count,
                "source_sha256": value.source_sha256,
            }
            for name, value in chunks.items()
        },
        "mapping_audits": {
            "TRUE": mapping_audit(true_mapping, program),
            "SHUFFLE": {**mapping_audit(shuffle_mapping, program), **shuffle_base_audit},
            "TOKEN": {**mapping_audit(token_mapping, program), **token_base_audit},
        },
        "initial_state_sha256": initial_hash,
        "invariants": {
            "legal_words": len(program.words),
            "choice_states": len(program.choice_states),
            "frame_shape": list(frames.shape),
            "frame_injective": len(np.unique(np.packbits(frames, axis=1), axis=0)) == pcbr.LEGAL_HANGUL,
            "semantic_target_counts_equal": len({chunks[name].target_count for name in chunks}) == 3,
            "input_excludes_next_word_first_character": True,
            "gold_morphology_srl_particle_list": False,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "provenance": {
            "code_path": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "contract_path": str(CONTRACT.resolve()),
            "contract_sha256": sha256_file(CONTRACT),
            "cache_path": str(args.cache.resolve()),
            "cache_sha256": sha256_file(args.cache),
            "train_slice_sha256": sha256_array(train_ids),
            "calibration_slice_sha256": sha256_array(calibration_ids),
            "test_slice_sha256": sha256_array(test_ids),
        },
    }
    exact_gates = {
        "legal_words_11185": len(program.words) == pcbr.LEGAL_WORDS,
        "choice_states_59": len(program.choice_states) == 59,
        "frame_injective": audit["invariants"]["frame_injective"],
        "slice_lengths_exact": (
            len(train_ids) == TRAIN_CHARACTERS
            and len(calibration_ids) == CALIBRATION_CHARACTERS
            and len(test_ids) == TEST_CHARACTERS
        ),
        "all_splits_have_targets": all(value.target_count > 0 for value in chunks.values()),
        "shuffle_choice_length_mismatch_zero": audit["mapping_audits"]["SHUFFLE"]["choice_length_mismatches"] == 0,
        "control_bijections": (
            audit["mapping_audits"]["SHUFFLE"]["bijection"]
            and audit["mapping_audits"]["TOKEN"]["bijection"]
        ),
        "parameter_count_positive": parameter_count > 0,
        "no_external_assets": not audit["invariants"]["external_pretrained_model_weight_embedding_teacher"],
    }
    audit["exact_gates"] = exact_gates
    if not all(exact_gates.values()):
        raise AssertionError(json.dumps(exact_gates, ensure_ascii=False))
    if args.mode == "AUDIT":
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return

    devices = [item.strip() for item in args.devices.split(",") if item.strip()]
    if not devices:
        raise ValueError("no devices")
    for device in devices:
        parsed = torch.device(device)
        if parsed.type == "cuda":
            if not torch.cuda.is_available() or parsed.index is None or parsed.index >= torch.cuda.device_count():
                raise RuntimeError(f"unavailable device {device}")
    epoch_orders = make_epoch_orders(len(chunks["train"].surface))
    jobs = []
    for index, (arm_name, mapping_name, state_mode) in enumerate(ARM_SPECS):
        jobs.append((
            arm_name, mapping_name, state_mode, mappings[mapping_name],
            program, frames, chunks, base_state, epoch_orders,
            devices[index % len(devices)],
        ))
    arm_results: dict[str, Any] = {}
    states: dict[str, dict[str, torch.Tensor]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = [executor.submit(train_arm, *job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            arm_name, result, state = future.result()
            arm_results[arm_name] = result
            states[arm_name] = state
            print(
                f"[{arm_name}] test_bpc={result['test']['target_bpc']:.6f} "
                f"epoch={result['best_epoch']} device={result['device']}",
                flush=True,
            )
    save_torch_once(args.checkpoint, {
        "schema": SCHEMA,
        "states": states,
        "initial_state_sha256": initial_hash,
        "code_sha256": sha256_file(Path(__file__).resolve()),
        "contract_sha256": sha256_file(CONTRACT),
    })

    test_encoded_true = encode_chunks(chunks["test"], true_mapping)
    true_model = NaturalPCBR(program, frames)
    true_model.load_state_dict(states["TRUE_PCBR"], strict=True)
    true_device = torch.device(devices[0])
    true_model = true_model.to(true_device)
    true_base = evaluate(true_model, test_encoded_true, "PCBR", true_device)
    causal = {}
    for ablation in ("ZERO_MEMORY", "RESET_EACH_WORD", "POSTFIX_PERMUTE", "CONTENT_PERMUTE"):
        active = evaluate(true_model, test_encoded_true, "PCBR", true_device, ablation)
        causal[ablation] = {
            "target_bpc": active["target_bpc"],
            "delta_target_bpc": active["target_bpc"] - true_base["target_bpc"],
            "delta_overall_bpc": (
                active["target_bpc"] - true_base["target_bpc"]
            ) * true_base["application_mass"],
        }
    reloaded = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    reload_model = NaturalPCBR(program, frames)
    reload_model.load_state_dict(reloaded["states"]["TRUE_PCBR"], strict=True)
    reload_model = reload_model.to(true_device)
    reload_eval = evaluate(reload_model, test_encoded_true, "PCBR", true_device)
    strict_reload_error = abs(reload_eval["target_bpc"] - true_base["target_bpc"])
    zero_feature = torch.zeros(4, INPUT_BITS)
    mass_error = legal_mass_audit(reload_model.cpu(), zero_feature, program)

    def target_bpc(name: str) -> float:
        return float(arm_results[name]["test"]["target_bpc"])

    application_mass = float(arm_results["TRUE_PCBR"]["test"]["application_mass"])
    gains = {
        "TRUE": (target_bpc("TRUE_LOCAL") - target_bpc("TRUE_PCBR")) * application_mass,
        "SHUFFLE": (target_bpc("SHUFFLE_LOCAL") - target_bpc("SHUFFLE_PCBR")) * application_mass,
        "TOKEN": (target_bpc("TOKEN_LOCAL") - target_bpc("TOKEN_PCBR")) * application_mass,
        "TRUE_over_FIFO": (target_bpc("TRUE_FIFO") - target_bpc("TRUE_PCBR")) * application_mass,
    }
    ownership = {
        "TRUE_minus_SHUFFLE_gain": gains["TRUE"] - gains["SHUFFLE"],
        "TRUE_minus_TOKEN_gain": gains["TRUE"] - gains["TOKEN"],
    }
    true_fractions = np.asarray(
        arm_results["TRUE_PCBR"]["test"]["address_fractions"], dtype=np.float64,
    )
    gates = {
        "true_over_local_ge_0_10": gains["TRUE"] >= 0.10,
        "true_over_fifo_ge_0_05": gains["TRUE_over_FIFO"] >= 0.05,
        "ownership_over_shuffle_ge_0_05": ownership["TRUE_minus_SHUFFLE_gain"] >= 0.05,
        "ownership_over_token_ge_0_05": ownership["TRUE_minus_TOKEN_gain"] >= 0.05,
        "zero_memory_causal_ge_0_02": causal["ZERO_MEMORY"]["delta_overall_bpc"] >= 0.02,
        "reset_each_word_causal_ge_0_02": causal["RESET_EACH_WORD"]["delta_overall_bpc"] >= 0.02,
        "postfix_permute_causal_ge_0_02": causal["POSTFIX_PERMUTE"]["delta_overall_bpc"] >= 0.02,
        "content_permute_causal_ge_0_02": causal["CONTENT_PERMUTE"]["delta_overall_bpc"] >= 0.02,
        "all_addresses_ge_0_05": bool(np.all(true_fractions >= 0.05)),
        "maximum_address_le_0_70": float(true_fractions.max()) <= 0.70,
        "application_mass_ge_0_15": application_mass >= 0.15,
        "strict_reload_le_1e_9": strict_reload_error <= 1e-9,
        "legal_mass_error_le_1e_6": mass_error <= 1e-6,
        "all_finite": all(bool(result["finite"]) for result in arm_results.values()),
        "exact_audit": all(exact_gates.values()),
    }
    passed = all(gates.values())
    result = {
        **audit,
        "mode": "RUN",
        "verdict": "PASS_PCBR_NATURAL_WORDSTART" if passed else "KILL_PCBR_NATURAL_WORDSTART",
        "arms": {name: arm_results[name] for name, _, _ in ARM_SPECS},
        "overall_bpc_gains": gains,
        "ownership": ownership,
        "causal_audit": causal,
        "strict_reload_target_bpc_error": strict_reload_error,
        "sampled_legal_mass_error_max": mass_error,
        "checkpoint": {
            "path": str(args.checkpoint.resolve()),
            "sha256": sha256_file(args.checkpoint),
            "bytes": args.checkpoint.stat().st_size,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "One sealed 1M-character natural word-start PCBR gate. No full-LM, "
            "scaling, RWKV/Transformer, novelty, or hardware-efficiency claim."
        ),
    }
    save_json_once(args.output, result)
    print(json.dumps({
        "verdict": result["verdict"],
        "gains": gains,
        "ownership": ownership,
        "causal": causal,
        "gates": gates,
        "output": str(args.output.resolve()),
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
