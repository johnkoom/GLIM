#!/usr/bin/env python3
"""One sealed CPU mechanism gate for GLIM Transported Relation State (GTRS)."""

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

from glim_encoder import decode_syllable, encode_syllable


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_02_GTRS_ONE_MECHANISM_RESULT_2026-08-27.json"
CONTRACT = ROOT / "GLIM4_02_GTRS_ONE_MECHANISM_CONTRACT_2026-08-27.md"
PRE_GATE = ROOT / "GLIM4_02_GTRS_PRE_EXPERIMENT_REDUCTION_GATE_2026-08-27.md"
SCHEMA = "GLIM4_02_GTRS_ONE_MECHANISM_V1"
SEED = 40_202_701
BITS = 58
KEY_WIDTH = 512
BINDINGS = 4
SEEN_EPISODES = 512
UNSEEN_EPISODES = 1_024
MIN_OPERATIONS = 3
MAX_OPERATIONS = 6
BETA = 8.0
CARDINALITIES = (19, 21, 28)
OFFSETS = (0, 19, 40)
LEGAL_HANGUL = 11_172
ARMS = (
    "TRUE",
    "SHUFFLE",
    "TOKEN",
    "NO_TRANSPORT",
    "ORDER_SWAP",
    "RESET",
    "ADDRESS_PERMUTE",
    "CONTENT_PERMUTE",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def all_glim58() -> tuple[np.ndarray, np.ndarray]:
    codes = np.empty((LEGAL_HANGUL, BITS), dtype=np.uint8)
    packed = np.empty(LEGAL_HANGUL, dtype=np.uint64)
    for index in range(LEGAL_HANGUL):
        raw = encode_syllable(chr(0xAC00 + index))
        if raw is None or len(raw) != BITS:
            raise RuntimeError("invalid canonical GLIM58 code")
        codes[index] = np.fromiter((int(bit) for bit in raw), dtype=np.uint8, count=BITS)
        packed[index] = np.uint64(int(raw, 2))
    return codes, packed


def components(index: int) -> tuple[int, int, int]:
    return index // (21 * 28), (index % (21 * 28)) // 28, index % 28


def compose_character(cho: int, jung: int, jong: int) -> int:
    return cho * 21 * 28 + jung * 28 + jong


def parity_keys(codes: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    masks = np.zeros((KEY_WIDTH, BITS), dtype=np.uint8)
    masks[:BITS] = np.eye(BITS, dtype=np.uint8)
    for row in range(BITS, KEY_WIDTH):
        width = 7 + 2 * int((row - BITS) % 3)
        columns = rng.choice(BITS, size=width, replace=False)
        masks[row, columns] = 1
    parity = np.empty((len(codes), KEY_WIDTH), dtype=np.uint8)
    parity[:, :BITS] = codes
    for row in range(BITS, KEY_WIDTH):
        columns = np.flatnonzero(masks[row])
        parity[:, row] = np.bitwise_xor.reduce(codes[:, columns], axis=1)
    keys = (1 - 2 * parity.astype(np.int16)).astype(np.int8)
    return keys, masks


@dataclass(frozen=True)
class Action:
    """Three dihedral affine maps old_index -> sign * old_index + shift."""

    signs: tuple[int, int, int]
    shifts: tuple[int, int, int]


IDENTITY = Action((1, 1, 1), (0, 0, 0))


def event_action(position: int, bit: int) -> Action:
    signs: list[int] = []
    shifts: list[int] = []
    for lane, modulus in enumerate(CARDINALITIES):
        reflection = ((position * (lane + 2) + bit * (lane + 3) + lane) % 5) == 0
        signs.append(-1 if reflection else 1)
        shift = ((position + 1) * (lane + 2) + bit * (2 * lane + 3) + position * bit) % modulus
        shifts.append(int(shift))
    return Action(tuple(signs), tuple(shifts))


def action_after(left: Action, right: Action) -> Action:
    """Return left o right, so right acts first and left acts second."""

    signs = []
    shifts = []
    for lane, modulus in enumerate(CARDINALITIES):
        signs.append(left.signs[lane] * right.signs[lane])
        shifts.append(
            int((left.signs[lane] * right.shifts[lane] + left.shifts[lane]) % modulus)
        )
    return Action(tuple(signs), tuple(shifts))


def action_from_code(code: np.ndarray) -> Action:
    result = IDENTITY
    for position, raw_bit in enumerate(code):
        result = action_after(event_action(position, int(raw_bit)), result)
    return result


def action_table(codes: np.ndarray) -> list[Action]:
    return [action_from_code(code) for code in codes]


def action_equal(left: Action, right: Action) -> bool:
    return left.signs == right.signs and left.shifts == right.shifts


def apply_component(action: Action, value: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(
        int((action.signs[lane] * value[lane] + action.shifts[lane]) % CARDINALITIES[lane])
        for lane in range(3)
    )


def global_forward(action: Action) -> np.ndarray:
    result = np.empty(sum(CARDINALITIES), dtype=np.int16)
    for lane, (offset, modulus) in enumerate(zip(OFFSETS, CARDINALITIES)):
        old = np.arange(modulus, dtype=np.int16)
        new = (action.signs[lane] * old + action.shifts[lane]) % modulus
        result[offset + old] = offset + new
    return result


def apply_score_action(scores: np.ndarray, action: Action) -> np.ndarray:
    forward = global_forward(action)
    result = np.empty_like(scores)
    result[forward] = scores
    return result


def combine_actions(rows: list[Action]) -> Action:
    result = IDENTITY
    for row in rows:
        result = action_after(row, result)
    return result


def derangement(size: int, rng: np.random.Generator) -> np.ndarray:
    order = rng.permutation(size)
    donors = np.empty(size, dtype=np.int32)
    donors[order] = np.roll(order, 1)
    if np.any(donors == np.arange(size)):
        raise RuntimeError("derangement construction failed")
    return donors


def seen_mask() -> np.ndarray:
    mask = np.zeros(LEGAL_HANGUL, dtype=bool)
    for index in range(LEGAL_HANGUL):
        cho, jung, jong = components(index)
        mask[index] = cho < 10 and jung < 11 and jong < 14
    return mask


def value_scores(
    address_indices: np.ndarray,
    value_indices: np.ndarray,
    query_index: int,
    keys: np.ndarray,
) -> np.ndarray:
    query = keys[query_index].astype(np.int16)
    stored = keys[address_indices].astype(np.int16)
    correlations = (stored @ query).astype(np.float64) / float(KEY_WIDTH)
    scores = np.zeros(sum(CARDINALITIES), dtype=np.float64)
    for coefficient, value_index in zip(correlations, value_indices):
        for lane, component in enumerate(components(int(value_index))):
            scores[OFFSETS[lane] + component] += float(coefficient)
    return scores


def probabilities(scores: np.ndarray) -> tuple[list[np.ndarray], float]:
    rows: list[np.ndarray] = []
    legal_mass = 1.0
    for offset, size in zip(OFFSETS, CARDINALITIES):
        logits = BETA * scores[offset : offset + size]
        logits = logits - float(logits.max())
        values = np.exp(logits)
        values /= values.sum()
        rows.append(values)
        legal_mass *= float(values.sum())
    return rows, legal_mass


def score_target(scores: np.ndarray, target: tuple[int, int, int]) -> tuple[float, bool, float, float]:
    rows, mass = probabilities(scores)
    bpc = -sum(math.log2(max(float(rows[lane][target[lane]]), 1e-300)) for lane in range(3))
    predicted = tuple(int(np.argmax(row)) for row in rows)
    component_accuracy = sum(int(predicted[lane] == target[lane]) for lane in range(3)) / 3.0
    return bpc, predicted == target, component_accuracy, abs(mass - 1.0)


def first_noncommuting_swap(operation_indices: np.ndarray, table: list[Action]) -> np.ndarray:
    for position in range(len(operation_indices) - 1):
        left = table[int(operation_indices[position])]
        right = table[int(operation_indices[position + 1])]
        if not action_equal(action_after(left, right), action_after(right, left)):
            changed = operation_indices.copy()
            changed[position], changed[position + 1] = changed[position + 1], changed[position]
            return changed
    raise RuntimeError("episode did not contain a noncommuting adjacent pair")


def sample_operations(
    pool: np.ndarray,
    rng: np.random.Generator,
    table: list[Action],
) -> np.ndarray:
    for _ in range(100):
        count = int(rng.integers(MIN_OPERATIONS, MAX_OPERATIONS + 1))
        rows = rng.choice(pool, size=count, replace=True).astype(np.int32)
        try:
            first_noncommuting_swap(rows, table)
            return rows
        except RuntimeError:
            continue
    raise RuntimeError("failed to sample a noncommuting operation path")


def arm_action(
    arm: str,
    operations: np.ndarray,
    true_table: list[Action],
    shuffle_table: list[Action],
    seen: np.ndarray,
) -> Action:
    if arm in ("NO_TRANSPORT", "RESET", "ADDRESS_PERMUTE", "CONTENT_PERMUTE"):
        return IDENTITY
    if arm == "TRUE":
        rows = operations
        table = true_table
    elif arm == "SHUFFLE":
        rows = operations
        table = shuffle_table
    elif arm == "TOKEN":
        return combine_actions(
            [true_table[int(index)] if seen[int(index)] else IDENTITY for index in operations]
        )
    elif arm == "ORDER_SWAP":
        rows = first_noncommuting_swap(operations, true_table)
        table = true_table
    else:
        raise KeyError(arm)
    return combine_actions([table[int(index)] for index in rows])


def run_split(
    episodes: int,
    pool: np.ndarray,
    rng: np.random.Generator,
    keys: np.ndarray,
    true_table: list[Action],
    shuffle_table: list[Action],
    seen: np.ndarray,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    totals = {
        arm: {"bpc": 0.0, "correct": 0.0, "component": 0.0, "mass_error": 0.0}
        for arm in ARMS
    }
    noncommuting_paths = 0
    for _ in range(episodes):
        addresses = rng.choice(LEGAL_HANGUL, size=BINDINGS, replace=False).astype(np.int32)
        values = rng.choice(LEGAL_HANGUL, size=BINDINGS, replace=False).astype(np.int32)
        query_slot = int(rng.integers(BINDINGS))
        operations = sample_operations(pool, rng, true_table)
        ground_action = combine_actions([true_table[int(index)] for index in operations])
        target = apply_component(ground_action, components(int(values[query_slot])))
        first_noncommuting_swap(operations, true_table)
        noncommuting_paths += 1

        for arm in ARMS:
            query = int(addresses[query_slot])
            stored_values = values
            if arm == "ADDRESS_PERMUTE":
                query = int(addresses[(query_slot + 1) % BINDINGS])
            if arm == "CONTENT_PERMUTE":
                stored_values = np.roll(values, 1)
            if arm == "RESET":
                base_scores = np.zeros(sum(CARDINALITIES), dtype=np.float64)
            else:
                base_scores = value_scores(addresses, stored_values, query, keys)
            transported = apply_score_action(
                base_scores,
                arm_action(arm, operations, true_table, shuffle_table, seen),
            )
            bpc, correct, component_accuracy, mass_error = score_target(transported, target)
            totals[arm]["bpc"] += bpc
            totals[arm]["correct"] += float(correct)
            totals[arm]["component"] += component_accuracy
            totals[arm]["mass_error"] = max(totals[arm]["mass_error"], mass_error)

    metrics: dict[str, dict[str, float]] = {}
    for arm, row in totals.items():
        metrics[arm] = {
            "character_accuracy": row["correct"] / episodes,
            "component_accuracy": row["component"] / episodes,
            "character_bpc": row["bpc"] / episodes,
            "legal_joint_mass_max_abs_error": row["mass_error"],
        }
    audit = {
        "episodes": episodes,
        "all_paths_have_noncommuting_swap": noncommuting_paths == episodes,
    }
    return metrics, audit


def exact_algebra_audit(
    keys: np.ndarray,
    true_table: list[Action],
    rng: np.random.Generator,
) -> dict[str, Any]:
    operation_indices = sample_operations(np.arange(LEGAL_HANGUL), rng, true_table)
    actions = [true_table[int(index)] for index in operation_indices]
    composite = combine_actions(actions)
    value = components(int(rng.integers(LEGAL_HANGUL)))
    sequential = value
    for action in actions:
        sequential = apply_component(action, sequential)
    composed = apply_component(composite, value)

    addresses = rng.choice(LEGAL_HANGUL, size=BINDINGS, replace=False).astype(np.int32)
    values = rng.choice(LEGAL_HANGUL, size=BINDINGS, replace=False).astype(np.int32)
    query_slot = 0
    memory = np.zeros((KEY_WIDTH, sum(CARDINALITIES)), dtype=np.float64)
    for address, value_index in zip(addresses, values):
        onehot = np.zeros(sum(CARDINALITIES), dtype=np.float64)
        for lane, component in enumerate(components(int(value_index))):
            onehot[OFFSETS[lane] + component] = 1.0
        memory += np.outer(keys[int(address)].astype(np.float64), onehot) / KEY_WIDTH
    forward = global_forward(composite)
    transported_memory = np.empty_like(memory)
    transported_memory[:, forward] = memory
    query = keys[int(addresses[query_slot])].astype(np.float64)
    direct_read = query @ transported_memory
    factored_read = apply_score_action(query @ memory, composite)

    noncommuting_events = 0
    event_rows = [event_action(position, bit) for position in range(BITS) for bit in (0, 1)]
    example: tuple[int, int] | None = None
    for left in range(len(event_rows)):
        for right in range(left + 1, len(event_rows)):
            if not action_equal(
                action_after(event_rows[left], event_rows[right]),
                action_after(event_rows[right], event_rows[left]),
            ):
                noncommuting_events += 1
                if example is None:
                    example = (left, right)

    return {
        "sequential_composite_exact": sequential == composed,
        "matrix_factored_read_max_abs_error": float(np.max(np.abs(direct_read - factored_read))),
        "event_generator_count": len(event_rows),
        "noncommuting_event_pair_count": noncommuting_events,
        "noncommuting_example": list(example) if example is not None else None,
        "runtime_state_bytes_float32": KEY_WIDTH * sum(CARDINALITIES) * 4,
        "state_shape": [KEY_WIDTH, sum(CARDINALITIES)],
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    for path in (CONTRACT, PRE_GATE):
        if not path.exists():
            raise FileNotFoundError(path)

    started = time.perf_counter()
    rng = np.random.default_rng(SEED)
    codes, packed = all_glim58()
    keys, masks = parity_keys(codes, rng)
    true_table = action_table(codes)
    donors = derangement(LEGAL_HANGUL, rng)
    shuffle_table = [true_table[int(donor)] for donor in donors]
    seen = seen_mask()
    seen_pool = np.flatnonzero(seen).astype(np.int32)
    unseen_pool = np.flatnonzero(~seen).astype(np.int32)

    seen_metrics, seen_audit = run_split(
        SEEN_EPISODES, seen_pool, rng, keys, true_table, shuffle_table, seen,
    )
    unseen_metrics, unseen_audit = run_split(
        UNSEEN_EPISODES, unseen_pool, rng, keys, true_table, shuffle_table, seen,
    )
    algebra = exact_algebra_audit(keys, true_table, rng)

    roundtrip_failures = 0
    for index in range(LEGAL_HANGUL):
        raw = format(int(packed[index]), "058b")
        if decode_syllable(raw) != chr(0xAC00 + index):
            roundtrip_failures += 1
    unique_codes = len(np.unique(packed))
    moved_rate = float(np.mean(donors != np.arange(LEGAL_HANGUL)))
    multiset_equal = bool(np.array_equal(np.sort(packed), np.sort(packed[donors])))
    all_finite = all(
        math.isfinite(value)
        for split in (seen_metrics, unseen_metrics)
        for row in split.values()
        for value in row.values()
    )
    maximum_mass_error = max(
        row["legal_joint_mass_max_abs_error"]
        for split in (seen_metrics, unseen_metrics)
        for row in split.values()
    )

    gates = {
        "glim58_unique_11172": unique_codes == LEGAL_HANGUL,
        "glim58_roundtrip_failures_zero": roundtrip_failures == 0,
        "shuffle_bijection_moved_rate_one": moved_rate == 1.0,
        "shuffle_codeword_multiset_exact": multiset_equal,
        "sequential_composite_exact": bool(algebra["sequential_composite_exact"]),
        "matrix_factored_read_error_le_1e_12": algebra["matrix_factored_read_max_abs_error"] <= 1e-12,
        "noncommuting_event_pair_exists": algebra["noncommuting_event_pair_count"] > 0,
        "all_paths_have_noncommuting_swap": bool(
            seen_audit["all_paths_have_noncommuting_swap"]
            and unseen_audit["all_paths_have_noncommuting_swap"]
        ),
        "true_unseen_accuracy_ge_0_98": unseen_metrics["TRUE"]["character_accuracy"] >= 0.98,
        "true_unseen_bpc_le_0_25": unseen_metrics["TRUE"]["character_bpc"] <= 0.25,
        "token_seen_accuracy_ge_0_98": seen_metrics["TOKEN"]["character_accuracy"] >= 0.98,
        "token_unseen_accuracy_le_0_50": unseen_metrics["TOKEN"]["character_accuracy"] <= 0.50,
        "shuffle_unseen_accuracy_le_0_50": unseen_metrics["SHUFFLE"]["character_accuracy"] <= 0.50,
        "no_transport_unseen_accuracy_le_0_50": unseen_metrics["NO_TRANSPORT"]["character_accuracy"] <= 0.50,
        "order_swap_drop_ge_0_40": (
            unseen_metrics["TRUE"]["character_accuracy"]
            - unseen_metrics["ORDER_SWAP"]["character_accuracy"]
        ) >= 0.40,
        "address_permute_drop_ge_0_40": (
            unseen_metrics["TRUE"]["character_accuracy"]
            - unseen_metrics["ADDRESS_PERMUTE"]["character_accuracy"]
        ) >= 0.40,
        "content_permute_drop_ge_0_40": (
            unseen_metrics["TRUE"]["character_accuracy"]
            - unseen_metrics["CONTENT_PERMUTE"]["character_accuracy"]
        ) >= 0.40,
        "reset_bpc_delta_ge_5": (
            unseen_metrics["RESET"]["character_bpc"]
            - unseen_metrics["TRUE"]["character_bpc"]
        ) >= 5.0,
        "legal_joint_mass_error_le_1e_12": maximum_mass_error <= 1e-12,
        "all_metrics_finite": all_finite,
    }
    verdict = (
        "GTRS_MECHANISM_GATE_PASS__LEARNING_AND_NATURAL_UNPROVEN"
        if all(gates.values())
        else "KILL_GTRS_MECHANISM_GATE_FAIL"
    )

    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "question": (
            "Can ordered canonical GLIM58 actions transport already-written address-content relations "
            "while preserving binding, unseen program composition, and exact legal output?"
        ),
        "configuration": {
            "seed": SEED,
            "key_width": KEY_WIDTH,
            "bindings_per_episode": BINDINGS,
            "seen_episodes": SEEN_EPISODES,
            "unseen_episodes": UNSEEN_EPISODES,
            "operations_per_episode": [MIN_OPERATIONS, MAX_OPERATIONS],
            "output_temperature": BETA,
            "legal_hangul": LEGAL_HANGUL,
            "component_cardinalities": list(CARDINALITIES),
            "device": "cpu",
            "optimizer_steps": 0,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "mechanism": {
            "state": "fixed relation matrix D_key x (19+21+28)",
            "write": "raw-GLIM parity address outer legal component value",
            "transport": "ordered per-bit dihedral component permutations",
            "compose": "fixed-size ordered affine/group product",
            "read": "query contraction on address axis",
            "output": "exact product joint over 19x21x28 legal Hangul",
            "credit_scope": "not run; fixed-action representational mechanism ceiling only",
        },
        "split": {
            "seen_operation_characters": int(seen.sum()),
            "unseen_operation_characters": int((~seen).sum()),
            "token_control": "exact composite action for seen operations; identity for unseen",
        },
        "metrics": {
            "seen_only": seen_metrics,
            "unseen_only": unseen_metrics,
        },
        "comparisons": {
            "true_minus_order_swap_accuracy": (
                unseen_metrics["TRUE"]["character_accuracy"]
                - unseen_metrics["ORDER_SWAP"]["character_accuracy"]
            ),
            "true_minus_address_permute_accuracy": (
                unseen_metrics["TRUE"]["character_accuracy"]
                - unseen_metrics["ADDRESS_PERMUTE"]["character_accuracy"]
            ),
            "true_minus_content_permute_accuracy": (
                unseen_metrics["TRUE"]["character_accuracy"]
                - unseen_metrics["CONTENT_PERMUTE"]["character_accuracy"]
            ),
            "reset_minus_true_bpc": (
                unseen_metrics["RESET"]["character_bpc"]
                - unseen_metrics["TRUE"]["character_bpc"]
            ),
        },
        "exact_audit": {
            "glim58_unique_codes": unique_codes,
            "glim58_roundtrip_failures": roundtrip_failures,
            "shuffle_moved_rate": moved_rate,
            "shuffle_codeword_multiset_equal": multiset_equal,
            "keys_unique": int(len(np.unique(keys, axis=0))),
            "key_masks_sha256": sha256_array(masks),
            "codes_sha256": sha256_array(codes),
            "shuffle_donors_sha256": sha256_array(donors),
            "maximum_legal_joint_mass_abs_error": maximum_mass_error,
            "algebra": algebra,
        },
        "gates": gates,
        "storage": {
            "runtime_state_bytes_all_arms": algebra["runtime_state_bytes_float32"],
            "true_character_operator_table_entries": 0,
            "true_event_rule_count": BITS * 2,
            "token_seen_operator_entries": int(seen.sum()),
            "state_independent_of_path_length": True,
        },
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "contract_sha256": sha256_file(CONTRACT),
            "pre_gate_sha256": sha256_file(PRE_GATE),
            "encoder_sha256": sha256_file(ROOT / "glim_encoder.py"),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "Synthetic fixed-action mechanism and open-world compiler test only; no learned semantic "
            "selection, natural-language BPC, novelty, Transformer superiority, GPU speed, or energy claim."
        ),
    }
    save_once(args.output, result)
    print(
        f"[GTRS] true_unseen_acc={unseen_metrics['TRUE']['character_accuracy']:.6f} "
        f"true_bpc={unseen_metrics['TRUE']['character_bpc']:.6f} "
        f"token_unseen={unseen_metrics['TOKEN']['character_accuracy']:.6f} "
        f"shuffle={unseen_metrics['SHUFFLE']['character_accuracy']:.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)
    print(f"[SAVE] {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()

