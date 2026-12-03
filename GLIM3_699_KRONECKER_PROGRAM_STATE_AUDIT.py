#!/usr/bin/env python3
"""GLIM3-699: CPU engineering audit for Kronecker Program State."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim
import GLIM3_625_627_MATH_BRAIN_COMMON as common
import GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_LOCAL as g628
import GLIM3_688_GLIM_RELATIONAL_DELTA_CONTEXT_AUDIT as g688


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_699_KRONECKER_PROGRAM_STATE_AUDIT.json"
N = 4
LANES = 8
LAYERS = 4
HIDDEN = LANES * N**3
SHUFFLE_SEED = 630_078
OBSERVED_BPC_SLOPE = 0.09248
TARGET_BPC_GAIN = 0.10


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def cayley(skew: torch.Tensor) -> torch.Tensor:
    identity = torch.eye(skew.shape[-1], dtype=skew.dtype)
    return torch.linalg.solve(identity - skew, identity + skew)


def deterministic_generators() -> torch.Tensor:
    result = torch.empty(3, 2, N, N, dtype=torch.float64)
    row = torch.arange(1, N + 1, dtype=torch.float64).view(N, 1)
    col = torch.arange(1, N + 1, dtype=torch.float64).view(1, N)
    for role in range(3):
        for bit in range(2):
            raw = torch.sin((role + 1.7) * row + math.sqrt(bit + 2.0) * col)
            skew = raw - raw.T
            skew = 0.17 * skew / torch.linalg.matrix_norm(skew).clamp_min(1e-12)
            result[role, bit] = cayley(skew)
    return result


def compose(word: list[int], generators: torch.Tensor) -> torch.Tensor:
    operator = torch.eye(N, dtype=torch.float64)
    for bit in word:
        operator = generators[int(bit)] @ operator
    return operator


def frame_words(frame: torch.Tensor, hangul: bool) -> tuple[tuple[int, ...], ...]:
    words = g628.payload_words(frame, hangul)
    by_role: list[tuple[int, ...]] = [tuple(), tuple(), tuple()]
    for role, word in words:
        if role < 3:
            by_role[role] = tuple(int(value) for value in word)
    return tuple(by_role)


def mode_apply(state: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ia,jb,kc,abc->ijk", a, b, c, state)


def explicit_apply(state: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    operator = torch.kron(torch.kron(a, b), c)
    return (operator @ state.reshape(-1)).reshape(N, N, N)


def main() -> None:
    payload = np.load(g688.CACHE, allow_pickle=True)
    train = payload["train"].astype(np.int64, copy=False)[:10_000_000]
    chars = [str(value) for value in payload["chars"].tolist()]
    vocab = len(chars)
    frequency = np.bincount(train, minlength=vocab).astype(np.int64)
    frames = torch.stack(
        [torch.tensor(glim.build_glim_frame(character), dtype=torch.float32) for character in chars]
    )
    char2idx = {character: token for token, character in enumerate(chars)}
    shuffled, shuffle_audit = common.matched_frame_shuffle(
        frames, char2idx, frequency, SHUFFLE_SEED
    )

    hangul_mask = np.asarray(
        [len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3 for character in chars]
    )
    true_programs = [frame_words(frames[i], bool(hangul_mask[i])) for i in range(vocab)]
    shuffle_programs = [frame_words(shuffled[i], bool(hangul_mask[i])) for i in range(vocab)]
    hangul_true = [true_programs[i] for i in np.flatnonzero(hangul_mask)]
    hangul_shuffle = [shuffle_programs[i] for i in np.flatnonzero(hangul_mask)]
    moved = sum(left != right for left, right in zip(hangul_true, hangul_shuffle))

    legal_chars = [chr(0xAC00 + offset) for offset in range(11_172)]
    legal_frames = [torch.tensor(glim.build_glim_frame(character), dtype=torch.float32) for character in legal_chars]
    legal_programs = [frame_words(frame, True) for frame in legal_frames]
    axis_unique = [len({program[role] for program in legal_programs}) for role in range(3)]
    legal_unique = len(set(legal_programs))

    generators = deterministic_generators()
    torch.manual_seed(699_101)
    state = torch.randn(N, N, N, dtype=torch.float64)
    sample = legal_programs[6_999]
    operators = [compose(list(sample[role]), generators[role]) for role in range(3)]
    mode = mode_apply(state, *operators)
    explicit = explicit_apply(state, *operators)
    kron_error = float((mode - explicit).abs().max())

    noncommutator = float(
        torch.linalg.matrix_norm(
            generators[0, 0] @ generators[0, 1]
            - generators[0, 1] @ generators[0, 0]
        )
    )
    ordered_word = next(
        program[0] for program in legal_programs if len(program[0]) >= 3 and len(set(program[0])) == 2
    )
    forward = compose(list(ordered_word), generators[0])
    reverse = compose(list(reversed(ordered_word)), generators[0])
    order_sensitivity = float(torch.linalg.matrix_norm(forward - reverse))
    orthogonal_error = float(
        max(
            torch.linalg.matrix_norm(
                generators[role, bit].T @ generators[role, bit] - torch.eye(N, dtype=torch.float64)
            )
            for role in range(3)
            for bit in range(2)
        )
    )

    generator_params_per_layer = 3 * 2 * LANES * N * N
    explicit_factor_table_params_per_layer = int(hangul_mask.sum()) * 3 * LANES * N * N
    explicit_full_operator_params_per_layer = int(hangul_mask.sum()) * LANES * (N**3) ** 2
    kps_transition_mac = 3 * LANES * N**4
    dense_transition_mac = HIDDEN**2
    transition_saving = dense_transition_mac / kps_transition_mac
    required_scale_ratio = math.exp(TARGET_BPC_GAIN / OBSERVED_BPC_SLOPE)

    # Identity generators make every program and every control exactly identity.
    identity = torch.eye(N, dtype=torch.float64)
    zero_step_state = mode_apply(state, identity, identity, identity)
    step0_error = float((zero_step_state - state).abs().max())

    gates = {
        "axis_program_counts_19_21_28": axis_unique == [19, 21, 28],
        "all_11172_legal_programs_unique": legal_unique == 11_172,
        "modewise_equals_explicit_kronecker": kron_error <= 1e-10,
        "bit_generators_noncommutative": noncommutator >= 1e-4,
        "bit_order_changes_operator": order_sensitivity >= 1e-4,
        "orthogonal_generators": orthogonal_error <= 1e-10,
        "step0_identity": step0_error == 0.0,
        "shuffle_row_multiset_equal": bool(shuffle_audit["row_multiset_equal"]),
        "shuffle_programs_moved_ge_90pct": moved / len(hangul_true) >= 0.90,
        "transition_compute_headroom_ge_required_0_1_scale": transition_saving >= required_scale_ratio,
    }
    verdict = "OPEN_KPS_IMPLEMENTATION" if all(gates.values()) else "KILL_KPS_ENGINEERING_AUDIT"
    result: dict[str, Any] = {
        "experiment": "GLIM3_699_KRONECKER_PROGRAM_STATE_AUDIT_V1",
        "verdict": verdict,
        "cpu_only": True,
        "model_training": False,
        "configuration": {
            "mode_size": N,
            "lanes": LANES,
            "layers": LAYERS,
            "hidden": HIDDEN,
            "shuffle_seed": SHUFFLE_SEED,
        },
        "program_audit": {
            "axis_unique_programs": axis_unique,
            "legal_joint_programs": len(legal_programs),
            "legal_unique_joint_programs": legal_unique,
            "corpus_hangul_rows": int(hangul_mask.sum()),
            "shuffled_program_rows_moved": moved,
            "shuffled_program_moved_rate": moved / len(hangul_true),
            "true_program_sha256": hashlib.sha256(repr(hangul_true).encode("utf-8")).hexdigest(),
            "shuffle_program_sha256": hashlib.sha256(repr(hangul_shuffle).encode("utf-8")).hexdigest(),
        },
        "algebra_audit": {
            "modewise_explicit_max_error": kron_error,
            "generator_commutator_norm": noncommutator,
            "reversed_word_operator_distance": order_sensitivity,
            "generator_orthogonal_max_error": orthogonal_error,
            "step0_identity_error": step0_error,
        },
        "engineering": {
            "generator_params_per_layer": generator_params_per_layer,
            "explicit_token_factor_table_params_per_layer": explicit_factor_table_params_per_layer,
            "explicit_token_full_operator_params_per_layer": explicit_full_operator_params_per_layer,
            "factor_table_to_generator_param_ratio": explicit_factor_table_params_per_layer / generator_params_per_layer,
            "full_operator_to_generator_param_ratio": explicit_full_operator_params_per_layer / generator_params_per_layer,
            "kps_transition_mac_per_token_layer": kps_transition_mac,
            "dense_h512_transition_mac_per_token_layer": dense_transition_mac,
            "transition_mac_saving_ratio": transition_saving,
            "observed_bpc_per_ln_scale": OBSERVED_BPC_SLOPE,
            "scale_ratio_needed_for_0_1_bpc": required_scale_ratio,
            "note": "Core transition only; end-to-end wall time and BPC remain unproven.",
        },
        "shuffle_audit": shuffle_audit,
        "provenance": {
            "cache": str(Path(g688.CACHE).resolve()),
            "cache_sha256": g688.sha256_file(g688.CACHE),
            "train_sha256": g688.sha256_array(train),
            "frames_sha256": sha256_array(frames.numpy()),
        },
        "gates": gates,
        "claim_boundary": (
            "This proves a distinct, exact and cheap tensor-state primitive plus fair route maps. "
            "It does not prove learnability, heldout BPC, Transformer superiority, wall time, or GLIM ownership."
        ),
    }
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUT}")
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": verdict,
        "program_audit": result["program_audit"],
        "algebra_audit": result["algebra_audit"],
        "engineering": result["engineering"],
        "gates": gates,
    }, ensure_ascii=False, indent=2))
    print(f"[699-SAVE] {OUT}")


if __name__ == "__main__":
    main()
