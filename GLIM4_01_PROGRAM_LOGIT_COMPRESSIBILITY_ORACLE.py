#!/usr/bin/env python3
"""One sealed oracle audit of GLIM-tree compressibility of a learned flat head."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM4_01_CEPS_ONE_EXPERIMENT_LOCAL as experiment
import GLIM_GACTM_STATIC_COMPILER_AUDIT as grammar


SCHEMA = "GLIM4_01_PROGRAM_LOGIT_COMPRESSIBILITY_ORACLE_V1"
EXPECTED_CHECKPOINT_SHA256 = "a377c20a4dcad21f12845f181c64f2cbbbb884f67ff15291a7ee874439ef5f70"
EXPECTED_FULL_BPC = 4.346696629752582


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class HaarTree:
    trie: list[dict[int | str, int | bool]]
    node_leaf: np.ndarray
    counts: np.ndarray
    branch_nodes: np.ndarray
    left_counts: np.ndarray
    right_counts: np.ndarray


def build_haar_tree(words: list[str]) -> HaarTree:
    trie = grammar.build_trie(words)
    node_leaf = np.full(len(trie), -1, dtype=np.int32)
    for leaf, word in enumerate(words):
        node = 0
        for raw_bit in word:
            node = int(trie[node][int(raw_bit)])
        if node_leaf[node] >= 0:
            raise RuntimeError("duplicate leaf")
        node_leaf[node] = leaf
    counts = np.zeros(len(trie), dtype=np.int32)
    branch_nodes: list[int] = []
    for node in range(len(trie) - 1, -1, -1):
        if bool(trie[node]["terminal"]):
            counts[node] = 1
        else:
            counts[node] = sum(
                int(counts[int(trie[node][bit])]) for bit in (0, 1) if bit in trie[node]
            )
        if 0 in trie[node] and 1 in trie[node]:
            branch_nodes.append(node)
    branch_nodes.reverse()
    branch_array = np.asarray(branch_nodes, dtype=np.int32)
    left_counts = np.asarray(
        [counts[int(trie[node][0])] for node in branch_nodes], dtype=np.int32
    )
    right_counts = np.asarray(
        [counts[int(trie[node][1])] for node in branch_nodes], dtype=np.int32
    )
    return HaarTree(
        trie=trie,
        node_leaf=node_leaf,
        counts=counts,
        branch_nodes=branch_array,
        left_counts=left_counts,
        right_counts=right_counts,
    )


def transform(values: np.ndarray, tree: HaarTree) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    dimension = values.shape[1]
    sums = np.zeros((len(tree.trie), dimension), dtype=np.float64)
    for node, leaf in enumerate(tree.node_leaf):
        if leaf >= 0:
            sums[node] = values[int(leaf)]
    for node in range(len(tree.trie) - 1, -1, -1):
        if tree.node_leaf[node] >= 0:
            continue
        for bit in (0, 1):
            if bit in tree.trie[node]:
                sums[node] += sums[int(tree.trie[node][bit])]
    root_mean = sums[0] / float(tree.counts[0])
    coefficients = np.empty((len(tree.branch_nodes), dimension), dtype=np.float64)
    for index, node in enumerate(tree.branch_nodes):
        left = int(tree.trie[int(node)][0])
        right = int(tree.trie[int(node)][1])
        n_left = float(tree.counts[left])
        n_right = float(tree.counts[right])
        mean_left = sums[left] / n_left
        mean_right = sums[right] / n_right
        coefficients[index] = math.sqrt(n_left * n_right / (n_left + n_right)) * (
            mean_left - mean_right
        )
    input_energy = float(np.square(values.astype(np.float64)).sum())
    transform_energy = float(tree.counts[0] * np.square(root_mean).sum() + np.square(coefficients).sum())
    audit = {
        "input_energy": input_energy,
        "transform_energy": transform_energy,
        "energy_relative_error": abs(transform_energy - input_energy) / max(input_energy, 1.0e-30),
    }
    return root_mean, coefficients, audit


def reconstruct(
    root_mean: np.ndarray,
    coefficients: np.ndarray,
    tree: HaarTree,
    retained: np.ndarray,
) -> np.ndarray:
    coefficient_index = {int(node): index for index, node in enumerate(tree.branch_nodes)}
    output = np.empty((experiment.LEGAL_WORDS, len(root_mean)), dtype=np.float64)
    stack: list[tuple[int, np.ndarray]] = [(0, root_mean.copy())]
    while stack:
        node, current = stack.pop()
        leaf = int(tree.node_leaf[node])
        if leaf >= 0:
            output[leaf] = current
            continue
        has_zero = 0 in tree.trie[node]
        has_one = 1 in tree.trie[node]
        if has_zero and has_one:
            index = coefficient_index[node]
            if retained[index]:
                left = int(tree.trie[node][0])
                right = int(tree.trie[node][1])
                n_left = float(tree.counts[left])
                n_right = float(tree.counts[right])
                total = n_left + n_right
                coefficient = coefficients[index]
                left_value = current + math.sqrt(n_right / (n_left * total)) * coefficient
                right_value = current - math.sqrt(n_left / (n_right * total)) * coefficient
            else:
                left = int(tree.trie[node][0])
                right = int(tree.trie[node][1])
                left_value = current
                right_value = current
            stack.append((right, right_value))
            stack.append((left, left_value))
        else:
            child = int(tree.trie[node][0] if has_zero else tree.trie[node][1])
            stack.append((child, current))
    return output


def assignment_rows(rows: np.ndarray, assignment: np.ndarray) -> np.ndarray:
    leaf_values = np.empty_like(rows)
    leaf_values[assignment] = rows
    return leaf_values


def rows_back_to_characters(leaf_values: np.ndarray, assignment: np.ndarray) -> np.ndarray:
    return leaf_values[assignment]


@torch.no_grad()
def evaluate_rows(
    model: experiment.FlatFullModel,
    rows: np.ndarray,
    validation: np.ndarray,
    mapping: np.ndarray,
    window: int,
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    weight = torch.from_numpy(rows[:, :-1].astype(np.float32)).to(device)
    bias = torch.from_numpy(rows[:, -1].astype(np.float32)).to(device)
    starts = experiment.window_starts(len(validation), window)
    total_loss = 0.0
    total_characters = 0
    for left in range(0, len(starts), batch_size):
        batch_starts = starts[left : left + batch_size]
        inputs, targets = experiment.flat_batch(
            validation, mapping, batch_starts, window, device
        )
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            hidden, _ = model.gru(model.embedding(inputs))
            logits = F.linear(hidden, weight, bias)
            loss = F.cross_entropy(
                logits.reshape(-1, experiment.LEGAL_WORDS), targets.reshape(-1), reduction="sum"
            )
        total_loss += float(loss.double().cpu())
        total_characters += targets.numel()
    return total_loss / (total_characters * math.log(2.0))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=experiment.DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--retained", type=int, default=1024)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    checkpoint_sha256 = sha256_file(args.checkpoint)
    if checkpoint_sha256 != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("checkpoint SHA mismatch")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if payload["schema"] != experiment.SCHEMA or payload["arm"] != "FLAT_FULL":
        raise RuntimeError("checkpoint identity mismatch")
    config = payload["config"]
    model = experiment.FlatFullModel(int(config["input_size"]), int(config["hidden_size"]))
    incompatible = model.load_state_dict(payload["model_state"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(str(incompatible))
    device = torch.device(args.device)
    model = model.to(device)

    cache = np.load(args.cache, allow_pickle=True)
    characters = [str(value) for value in cache["chars"].tolist()]
    train = cache["train"][: int(config["train_chars"])].astype(np.int64, copy=False)
    validation = cache["val"][: args.validation_chars].astype(np.int64, copy=False)
    mapping = experiment.cache_word_indices(characters)
    frequency = np.bincount(train, minlength=len(characters))
    program = experiment.compile_program()
    shuffled_cache_mapping, shuffle_audit = experiment.length_frequency_shuffle(
        mapping, characters, frequency, program
    )
    true_assignment = np.arange(experiment.LEGAL_WORDS, dtype=np.int32)
    shuffle_assignment = true_assignment.copy()
    shuffle_assignment[mapping] = shuffled_cache_mapping
    if len(np.unique(shuffle_assignment)) != experiment.LEGAL_WORDS:
        raise RuntimeError("full shuffle assignment is not bijective")

    state = payload["model_state"]
    rows = np.concatenate(
        (
            state["output.weight"].numpy().astype(np.float64),
            state["output.bias"].numpy().astype(np.float64)[:, None],
        ),
        axis=1,
    )
    tree = build_haar_tree(list(program.words))
    arm_results: dict[str, Any] = {}
    reconstructed_rows: dict[str, np.ndarray] = {}
    for name, assignment in (("TRUE", true_assignment), ("SHUFFLE", shuffle_assignment)):
        leaf_values = assignment_rows(rows, assignment)
        root_mean, coefficients, energy_audit = transform(leaf_values, tree)
        all_retained = np.ones(len(coefficients), dtype=np.bool_)
        exact_leaf = reconstruct(root_mean, coefficients, tree, all_retained)
        exact_error = float(np.max(np.abs(exact_leaf - leaf_values)))
        energies = np.square(coefficients).sum(axis=1)
        selected = np.argsort(energies, kind="stable")[-args.retained :]
        retained_mask = np.zeros(len(coefficients), dtype=np.bool_)
        retained_mask[selected] = True
        compressed_leaf = reconstruct(root_mean, coefficients, tree, retained_mask)
        compressed_rows = rows_back_to_characters(compressed_leaf, assignment)
        reconstructed_rows[name] = compressed_rows
        arm_results[name] = {
            "branches": len(coefficients),
            "retained": int(retained_mask.sum()),
            "retained_energy_fraction": float(energies[retained_mask].sum() / energies.sum()),
            "full_reconstruction_max_abs_error": exact_error,
            "energy_audit": energy_audit,
        }

    full_bpc = evaluate_rows(
        model, rows, validation, mapping, args.window, args.batch_size, device
    )
    true_bpc = evaluate_rows(
        model, reconstructed_rows["TRUE"], validation, mapping,
        args.window, args.batch_size, device,
    )
    shuffle_bpc = evaluate_rows(
        model, reconstructed_rows["SHUFFLE"], validation, mapping,
        args.window, args.batch_size, device,
    )
    dimension = rows.shape[1]
    parameter_ratio = (args.retained + 1) * dimension / rows.size
    exact_gates = {
        "checkpoint_sha_exact": checkpoint_sha256 == EXPECTED_CHECKPOINT_SHA256,
        "full_head_bpc_replay_le_1e_8": abs(full_bpc - EXPECTED_FULL_BPC) <= 1.0e-8,
        "true_full_reconstruction_le_1e_5": arm_results["TRUE"]["full_reconstruction_max_abs_error"] <= 1.0e-5,
        "shuffle_full_reconstruction_le_1e_5": arm_results["SHUFFLE"]["full_reconstruction_max_abs_error"] <= 1.0e-5,
        "true_energy_error_le_1e_6": arm_results["TRUE"]["energy_audit"]["energy_relative_error"] <= 1.0e-6,
        "shuffle_energy_error_le_1e_6": arm_results["SHUFFLE"]["energy_audit"]["energy_relative_error"] <= 1.0e-6,
        "shuffle_moved_rate_one": shuffle_audit["moved_rate"] == 1.0,
        "shuffle_choice_length_mismatch_zero": shuffle_audit["choice_length_mismatches"] == 0,
    }
    result_gates = {
        "true_minus_full_le_0_10": true_bpc - full_bpc <= 0.10,
        "shuffle_minus_true_ge_0_05": shuffle_bpc - true_bpc >= 0.05,
        "retained_parameter_ratio_le_0_10": parameter_ratio <= 0.10,
    }
    result = {
        "schema": SCHEMA,
        "verdict": (
            "PASS_PROGRAM_LOGIT_COMPRESSION_SEPARATION"
            if all(exact_gates.values()) and all(result_gates.values())
            else "KILL_PROGRAM_LOGIT_COMPRESSION_ORACLE_FAIL"
        ),
        "configuration": {
            "checkpoint": str(args.checkpoint),
            "validation_chars": args.validation_chars,
            "window": args.window,
            "batch_size": args.batch_size,
            "retained_branch_coefficients": args.retained,
            "row_dimension": dimension,
        },
        "scores": {
            "full_bpc": full_bpc,
            "true_1024_bpc": true_bpc,
            "shuffle_1024_bpc": shuffle_bpc,
            "true_minus_full_bpc": true_bpc - full_bpc,
            "shuffle_minus_true_bpc": shuffle_bpc - true_bpc,
        },
        "compression": {
            "full_row_parameters": int(rows.size),
            "retained_row_parameters": int((args.retained + 1) * dimension),
            "retained_parameter_ratio": parameter_ratio,
            "arms": arm_results,
        },
        "shuffle_audit": shuffle_audit,
        "exact_gates": exact_gates,
        "result_gates": result_gates,
        "device": {
            "requested": args.device,
            "name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "checkpoint_sha256": checkpoint_sha256,
            "cache_sha256": sha256_file(args.cache),
            "experiment_code_sha256": sha256_file(Path(experiment.__file__)),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
