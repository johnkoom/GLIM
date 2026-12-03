#!/usr/bin/env python3
"""GLIM4-01: packed-bit Boolean rule learnability gate.

Training changes only integer clause masks and integer calibration counts.
Floating point is used solely to report heldout log loss.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


DEFAULT_OUTPUT = Path("GLIM4_01_BITFLOW_RULE_LEARNING_GATE.json")
SCHEMA = "GLIM4_01_BITFLOW_RULE_LEARNING_GATE_V1"


@dataclass(frozen=True)
class Clause:
    must_one: int
    must_zero: int
    support: int
    errors: int

    def audit(self, width: int) -> None:
        legal = (1 << width) - 1
        if self.must_one & self.must_zero:
            raise RuntimeError("clause requires a bit to be both zero and one")
        if (self.must_one | self.must_zero) & ~legal:
            raise RuntimeError("clause mask escaped the registered history width")
        if self.must_one == 0 and self.must_zero == 0:
            raise RuntimeError("empty clause is not allowed")


def histories_targets(bits: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    if not (1 <= width <= 63):
        raise ValueError("history width must be in [1, 63]")
    bits = np.asarray(bits, dtype=np.uint8)
    if len(bits) <= width:
        raise ValueError("bit stream shorter than history width")
    out_h = np.empty(len(bits) - width, dtype=np.uint64)
    out_y = bits[width:].copy()
    mask = (1 << width) - 1
    state = 0
    for value in bits[:width]:
        state = ((state << 1) | int(value)) & mask
    out_h[0] = np.uint64(state)
    for index in range(width + 1, len(bits)):
        state = ((state << 1) | int(bits[index - 1])) & mask
        out_h[index - width] = np.uint64(state)
    return out_h, out_y


def clause_match(histories: np.ndarray, clause: Clause) -> np.ndarray:
    one = np.uint64(clause.must_one)
    zero = np.uint64(clause.must_zero)
    return ((histories & one) == one) & ((histories & zero) == 0)


def _better_fraction(
    numerator: int, denominator: int,
    best_numerator: int, best_denominator: int,
) -> bool:
    return numerator * best_denominator > best_numerator * denominator


def _candidate_condition(
    histories: np.ndarray, seed: int, bit_positions: tuple[int, ...],
) -> tuple[np.ndarray, int, int]:
    must_one = 0
    must_zero = 0
    condition = np.ones(len(histories), dtype=np.bool_)
    for bit in bit_positions:
        flag = 1 << bit
        if seed & flag:
            must_one |= flag
            condition &= (histories & np.uint64(flag)) != 0
        else:
            must_zero |= flag
            condition &= (histories & np.uint64(flag)) == 0
    return condition, must_one, must_zero


def learn_class_clauses(
    histories: np.ndarray,
    targets: np.ndarray,
    target_value: int,
    width: int,
    max_clauses: int,
    max_literals: int,
    minimum_support: int,
    minimum_precision_num: int,
    minimum_precision_den: int,
) -> list[Clause]:
    positive = targets == target_value
    negative = ~positive
    uncovered = positive.copy()
    clauses: list[Clause] = []

    for _ in range(max_clauses):
        available = np.flatnonzero(uncovered)
        if len(available) < minimum_support:
            break
        seed_index = int(available[len(available) // 2])
        seed = int(histories[seed_index])
        matched = np.ones(len(histories), dtype=np.bool_)
        must_one = 0
        must_zero = 0
        used: set[int] = set()

        for _literal_round in range(max_literals):
            current_p = int(np.count_nonzero(matched & positive))
            current_n = int(np.count_nonzero(matched & negative))
            current_total = current_p + current_n
            if (
                current_p >= minimum_support
                and current_p * minimum_precision_den
                >= minimum_precision_num * current_total
            ):
                break

            best = None
            best_p = current_p
            best_n = current_n
            best_total = max(current_total, 1)
            unused = [bit for bit in range(width) if bit not in used]

            candidate_sets = [(bit,) for bit in unused]
            # XOR has zero single-literal information, so one exact two-literal
            # lookahead is part of the registered learner rather than a repair.
            if len(used) == 0:
                candidate_sets.extend(
                    (unused[left], unused[right])
                    for left in range(len(unused))
                    for right in range(left + 1, len(unused))
                )

            for additions in candidate_sets:
                condition, add_one, add_zero = _candidate_condition(
                    histories, seed, additions
                )
                candidate = matched & condition
                p_count = int(np.count_nonzero(candidate & positive))
                if p_count < minimum_support:
                    continue
                n_count = int(np.count_nonzero(candidate & negative))
                total = p_count + n_count
                if not _better_fraction(
                    p_count, max(total, 1), best_p, best_total
                ):
                    continue
                best = (additions, candidate, add_one, add_zero)
                best_p, best_n, best_total = p_count, n_count, total

            if best is None:
                break
            additions, matched, add_one, add_zero = best
            must_one |= add_one
            must_zero |= add_zero
            used.update(additions)

        p_count = int(np.count_nonzero(matched & positive))
        n_count = int(np.count_nonzero(matched & negative))
        total = p_count + n_count
        if (
            must_one | must_zero
            and p_count >= minimum_support
            and p_count * minimum_precision_den >= minimum_precision_num * total
        ):
            clause = Clause(must_one, must_zero, p_count, n_count)
            clause.audit(width)
            clauses.append(clause)
            uncovered &= ~matched
        else:
            uncovered[seed_index] = False

    return clauses


def margins(
    histories: np.ndarray,
    positive_clauses: list[Clause],
    negative_clauses: list[Clause],
) -> np.ndarray:
    value = np.zeros(len(histories), dtype=np.int16)
    for clause in positive_clauses:
        value += clause_match(histories, clause).astype(np.int16)
    for clause in negative_clauses:
        value -= clause_match(histories, clause).astype(np.int16)
    return value


def calibrate(votes: np.ndarray, targets: np.ndarray) -> dict[int, tuple[int, int]]:
    table: dict[int, tuple[int, int]] = {}
    for vote in np.unique(votes):
        selected = targets[votes == vote]
        table[int(vote)] = (int(np.count_nonzero(selected == 0)), int(np.count_nonzero(selected == 1)))
    return table


def probabilities(
    votes: np.ndarray,
    table: dict[int, tuple[int, int]],
    global_counts: tuple[int, int],
) -> np.ndarray:
    out = np.empty(len(votes), dtype=np.float64)
    for index, vote in enumerate(votes):
        zero, one = table.get(int(vote), global_counts)
        out[index] = (one + 1.0) / (zero + one + 2.0)
    return out


def bpc(targets: np.ndarray, probability_one: np.ndarray) -> float:
    chosen = np.where(targets == 1, probability_one, 1.0 - probability_one)
    return float(-np.log2(np.clip(chosen, 1e-12, 1.0)).mean())


def prior_probability(targets: np.ndarray) -> float:
    return float((int(np.count_nonzero(targets)) + 1) / (len(targets) + 2))


def generate_recurrence(task: str, length: int, seed: int, noise_num: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=length, dtype=np.uint8)
    start = 17
    for index in range(start, length):
        if task == "COPY13":
            value = int(bits[index - 13])
        elif task == "XOR5_17":
            value = int(bits[index - 5] ^ bits[index - 17])
        else:
            raise ValueError(task)
        if int(rng.integers(0, 100)) < noise_num:
            value ^= 1
        bits[index] = value
    return bits


def generate_glim_grammar(characters: int, seed: int) -> np.ndarray:
    import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713

    rng = np.random.default_rng(seed)
    codepoints = rng.integers(0xAC00, 0xD7A4, size=characters)
    stream: list[int] = []
    for codepoint in codepoints:
        word = g713.encode_variable(chr(int(codepoint)), 1)
        stream.extend(1 if bit == "1" else 0 for bit in word)
    return np.asarray(stream, dtype=np.uint8)


def clause_json(clause: Clause) -> dict[str, int]:
    return {
        "must_one": int(clause.must_one),
        "must_zero": int(clause.must_zero),
        "support": clause.support,
        "errors": clause.errors,
        "literal_count": int((clause.must_one | clause.must_zero).bit_count()),
    }


def run_task(
    name: str,
    train_bits: np.ndarray,
    calibration_bits: np.ndarray,
    test_bits: np.ndarray,
    args: argparse.Namespace,
) -> dict:
    train_h, train_y = histories_targets(train_bits, args.width)
    cal_h, cal_y = histories_targets(calibration_bits, args.width)
    test_h, test_y = histories_targets(test_bits, args.width)

    positive = learn_class_clauses(
        train_h, train_y, 1, args.width, args.clauses, args.max_literals,
        args.minimum_support, args.precision_num, args.precision_den,
    )
    negative = learn_class_clauses(
        train_h, train_y, 0, args.width, args.clauses, args.max_literals,
        args.minimum_support, args.precision_num, args.precision_den,
    )
    if not positive or not negative:
        raise RuntimeError(f"{name}: both clause polarities were not learned")

    cal_votes = margins(cal_h, positive, negative)
    test_votes = margins(test_h, positive, negative)
    table = calibrate(cal_votes, cal_y)
    global_counts = (int(np.count_nonzero(cal_y == 0)), int(np.count_nonzero(cal_y == 1)))
    prediction_probability = probabilities(test_votes, table, global_counts)
    learned_bpc = bpc(test_y, prediction_probability)
    prior = prior_probability(train_y)
    global_bpc = bpc(test_y, np.full(len(test_y), prior, dtype=np.float64))
    prediction = (prediction_probability >= 0.5).astype(np.uint8)
    accuracy = float(np.mean(prediction == test_y))

    return {
        "task": name,
        "train_examples": int(len(train_y)),
        "calibration_examples": int(len(cal_y)),
        "test_examples": int(len(test_y)),
        "positive_clauses": [clause_json(row) for row in positive],
        "negative_clauses": [clause_json(row) for row in negative],
        "learned_bpc": learned_bpc,
        "global_prior_bpc": global_bpc,
        "bpc_gain": global_bpc - learned_bpc,
        "accuracy": accuracy,
        "vote_min": int(test_votes.min()),
        "vote_max": int(test_votes.max()),
        "calibration_bins": {
            str(key): {"zero": value[0], "one": value[1]}
            for key, value in sorted(table.items())
        },
    }


def result_hash(tasks: dict) -> str:
    payload = json.dumps(tasks, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--clauses", type=int, default=16)
    parser.add_argument("--max-literals", type=int, default=6)
    parser.add_argument("--minimum-support", type=int, default=48)
    parser.add_argument("--precision-num", type=int, default=9)
    parser.add_argument("--precision-den", type=int, default=10)
    parser.add_argument("--synthetic-train-bits", type=int, default=60_000)
    parser.add_argument("--synthetic-cal-bits", type=int, default=20_000)
    parser.add_argument("--synthetic-test-bits", type=int, default=20_000)
    parser.add_argument("--grammar-train-chars", type=int, default=4_000)
    parser.add_argument("--grammar-cal-chars", type=int, default=1_000)
    parser.add_argument("--grammar-test-chars", type=int, default=1_000)
    return parser.parse_args()


def execute(args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    tasks = {
        "COPY13": run_task(
            "COPY13",
            generate_recurrence("COPY13", args.synthetic_train_bits, 40101),
            generate_recurrence("COPY13", args.synthetic_cal_bits, 40102),
            generate_recurrence("COPY13", args.synthetic_test_bits, 40103),
            args,
        ),
        "XOR5_17": run_task(
            "XOR5_17",
            generate_recurrence("XOR5_17", args.synthetic_train_bits, 40111),
            generate_recurrence("XOR5_17", args.synthetic_cal_bits, 40112),
            generate_recurrence("XOR5_17", args.synthetic_test_bits, 40113),
            args,
        ),
        "GLIM_GRAMMAR": run_task(
            "GLIM_GRAMMAR",
            generate_glim_grammar(args.grammar_train_chars, 40121),
            generate_glim_grammar(args.grammar_cal_chars, 40122),
            generate_glim_grammar(args.grammar_test_chars, 40123),
            args,
        ),
    }
    copy = tasks["COPY13"]
    xor = tasks["XOR5_17"]
    gates = {
        "copy_accuracy_ge_0_95": copy["accuracy"] >= 0.95,
        "copy_gain_ge_0_50": copy["bpc_gain"] >= 0.50,
        "xor_accuracy_ge_0_90": xor["accuracy"] >= 0.90,
        "xor_gain_ge_0_50": xor["bpc_gain"] >= 0.50,
        "both_polarities_learned": all(
            row["positive_clauses"] and row["negative_clauses"]
            for row in tasks.values()
        ),
    }
    verdict = (
        "PASS_BITFLOW_RULE_LEARNABILITY"
        if all(gates.values())
        else "KILL_GLIM4_01_LEARNABILITY_GATE_FAIL"
    )
    return {
        "schema": SCHEMA,
        "algorithm": "packed Boolean sequential-cover rule learner",
        "learning_state": "integer clause masks and integer calibration counts",
        "float_boundary": "heldout probability and log2 reporting only",
        "config": vars(args) | {"output": str(args.output)},
        "tasks": tasks,
        "task_hash": result_hash(tasks),
        "gates": gates,
        "verdict": verdict,
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    args = parse_args()
    result = execute(args)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for name, row in result["tasks"].items():
        print(
            f"[{name}] bpc={row['learned_bpc']:.6f} "
            f"gain={row['bpc_gain']:+.6f} acc={row['accuracy']:.4f} "
            f"clauses={len(row['positive_clauses'])}+{len(row['negative_clauses'])}"
        )
    print(f"[VERDICT] {result['verdict']} hash={result['task_hash']}")


if __name__ == "__main__":
    main()
