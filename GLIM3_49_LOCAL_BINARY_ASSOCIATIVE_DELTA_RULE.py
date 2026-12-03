#!/usr/bin/env python3
"""GLIM3_49: error-gated GLIM binary associative delta rule.

A marginal relation histogram cannot preserve which context was paired with
which outcome. This operator stores the last 16 learned binary key/value outer
products in an exact sliding low-bit matrix. Writing and reading use the same
fixed XOR-parity address compiled from the reversible 58-bit GLIM frame, so key
alignment does not need to be learned. The previous frame is retained exactly
and paired with the current frame. Retrieval uses integer add/subtract only.

The matched control writes every observed GLIM transition. The candidate first
predicts the current frame from the previous-frame address and writes only the
incorrect frame bits. Correctly predicted frequent transitions stop reinforcing
themselves. Every ternary correction expires exactly after 16 steps.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_49_local_binary_associative_delta_rule_results.json"
CODE_VERSION = "GLIM3_49_LOCAL_BINARY_ASSOCIATIVE_DELTA_RULE_V1"

FAST_BITS = 128
KEY_BITS = 24
VALUE_BITS = g34.FRAME_BITS
MATRIX_LANES = KEY_BITS * VALUE_BITS
WINDOW = 16
RING_BITS = WINDOW * MATRIX_LANES
PREVIOUS_BITS = g34.FRAME_BITS
SIMULATOR_LANES = FAST_BITS + PREVIOUS_BITS + MATRIX_LANES + RING_BITS
COUNT_STORAGE_BITS = 6
LOGICAL_STATE_BITS = (
    FAST_BITS + PREVIOUS_BITS + COUNT_STORAGE_BITS * MATRIX_LANES + RING_BITS + WINDOW
)
READ_BITS = FAST_BITS + 2 * VALUE_BITS

ASSOCIATIVE_STEPS = 220
ASSOCIATIVE_ACCURACY_GATE = 0.85
ASSOCIATIVE_RELATIVE_GATE = -0.05
MEMORY_ABLATION_DROP_GATE = 0.50

BASE_MODEL = g34.TinyGLIMMeaningLM


def integer_ste(value: torch.Tensor) -> torch.Tensor:
    clipped = value.clamp(-WINDOW, WINDOW)
    rounded = clipped.round()
    return clipped + (rounded - clipped).detach()


def confidence_plane(score: torch.Tensor) -> torch.Tensor:
    hard = torch.where(
        score.abs() >= KEY_BITS,
        torch.ones_like(score),
        -torch.ones_like(score),
    )
    surrogate = (score.abs() / KEY_BITS).clamp(0.0, 1.0) * 2.0 - 1.0
    return surrogate + (hard - surrogate).detach()


def build_parity_mask() -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(480058)
    mask = torch.randint(
        0, 2, (KEY_BITS, g34.FRAME_BITS), generator=generator, dtype=torch.int64
    ).bool()
    if not mask.any(dim=-1).all():
        raise AssertionError("empty GLIM parity address row")
    return mask


class BinaryAssociativeCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.fast_current = g34.BinaryLinear(g34.WORD_BITS, FAST_BITS)
        self.fast_memory = g34.BinaryLinear(FAST_BITS, FAST_BITS)
        self.fast_delta = g34.BinaryLinear(g34.WORD_BITS, FAST_BITS)
        self.fast_direction = g34.BinaryLinear(g34.WORD_BITS, FAST_BITS)
        self.register_buffer("parity_mask", build_parity_mask())

    def address(self, frame: torch.Tensor) -> torch.Tensor:
        selected = torch.where(
            self.parity_mask.unsqueeze(0),
            frame.unsqueeze(1),
            torch.ones(1, device=frame.device, dtype=frame.dtype),
        )
        return selected.prod(dim=-1)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        fast = torch.ones(batch, FAST_BITS, device=device)
        previous = torch.ones(batch, PREVIOUS_BITS, device=device)
        matrix = torch.zeros(batch, MATRIX_LANES, device=device)
        ring = torch.zeros(batch, RING_BITS, device=device)
        return torch.cat((fast, previous, matrix, ring), dim=-1)

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        fast, previous, flat_matrix, flat_ring = state.split(
            (FAST_BITS, PREVIOUS_BITS, MATRIX_LANES, RING_BITS), dim=-1
        )
        matrix = flat_matrix.reshape(-1, KEY_BITS, VALUE_BITS)
        ring = flat_ring.reshape(-1, WINDOW, MATRIX_LANES)

        relation = g34.binary_product(word, fast[:, : g34.WORD_BITS])
        direction = torch.where(relation < 0, word, fast[:, : g34.WORD_BITS])
        fast_next = g34.hard_sign(
            (
                self.fast_current(word)
                + self.fast_memory(fast)
                + self.fast_delta(relation)
                + self.fast_direction(direction)
            )
            / math.sqrt(4.0)
        )

        frame = word[:, : g34.FRAME_BITS]
        learned_key = self.address(previous)
        learned_query = self.address(frame)
        value = frame
        write_key = learned_key
        read_query = learned_query

        pre_update_score = torch.bmm(
            write_key.unsqueeze(1), matrix
        ).squeeze(1)
        pre_update_prediction = g34.hard_sign(pre_update_score)
        mismatch = pre_update_prediction.ne(value).float()
        write_mask = mismatch if self.config.second_round else torch.ones_like(mismatch)
        association = g34.binary_product(
            write_key.unsqueeze(-1), value.unsqueeze(-2)
        ) * write_mask.unsqueeze(1)
        association = association.reshape(-1, MATRIX_LANES)
        outgoing = ring[:, -1]
        next_ring = torch.cat((association[:, None], ring[:, :-1]), dim=1)
        next_matrix_flat = integer_ste(flat_matrix + association - outgoing)
        next_matrix = next_matrix_flat.reshape(-1, KEY_BITS, VALUE_BITS)

        # Logical inference is KEY_BITS groups of signed integer add/subtract.
        retrieved_score = torch.bmm(
            read_query.unsqueeze(1), next_matrix
        ).squeeze(1)
        retrieved = g34.hard_sign(retrieved_score)
        confidence = confidence_plane(retrieved_score)
        read = torch.cat((fast_next, retrieved, confidence), dim=-1)
        next_state = torch.cat(
            (
                fast_next,
                frame,
                next_matrix_flat,
                next_ring.reshape(-1, RING_BITS),
            ),
            dim=-1,
        )
        return next_state, read, {
            "relation": relation,
            "error": value,
            "key": write_key,
            "query": read_query,
            "write_fraction": write_mask.mean(),
            "matrix_mean_abs": next_matrix_flat.abs().mean(),
            "matrix_saturation": (next_matrix_flat.abs() >= WINDOW).float().mean(),
        }

    def eligible_ops(self) -> int:
        fast_ops = 3 * g34.WORD_BITS * FAST_BITS + FAST_BITS * FAST_BITS
        query_ops = KEY_BITS * VALUE_BITS
        # Parity addresses use XOR reductions; only XNOR-eligible work is counted.
        return fast_ops + query_ops


class AssociativeMeaningLM(BASE_MODEL):
    def __init__(self, frame_table: torch.Tensor, config: g34.CellConfig) -> None:
        super().__init__(frame_table, config)
        self.output = g34.BinaryLinear(READ_BITS, g34.FRAME_BITS)

    def eligible_xnor_ops(self) -> int:
        return (
            int(self.cell.eligible_ops())
            + READ_BITS * g34.FRAME_BITS
            + self.frame_table.size(0) * g34.FRAME_BITS
        )


def build_cell(config: g34.CellConfig) -> BinaryAssociativeCell:
    if config.name == "direct_xnor" or config.family == "associative_delta":
        return BinaryAssociativeCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor", "associative_delta", rotation=1, second_round=False
        ),
        g34.CellConfig(
            "binary_associative_delta_rule",
            "associative_delta",
            rotation=1,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = SIMULATOR_LANES
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_49_LOCAL_BINARY_ASSOCIATIVE_DELTA_RULE"
    g34.EXPERIMENT_QUESTION = (
        "Can mismatch-only finite-window GLIM relation writes preserve associative "
        "recall while preventing frequent transitions from reinforcing a basin?"
    )
    g34.VERDICT_HEADER = "GLIM3 49 - BINARY ASSOCIATIVE DELTA RULE VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g34.TinyGLIMMeaningLM = AssociativeMeaningLM


def associative_batch(
    batch: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    random_values = torch.rand((batch, 4), generator=generator, device=device)
    value_permutation = random_values.argsort(dim=-1) + 4
    random_keys = torch.rand((batch, 4), generator=generator, device=device)
    key_order = random_keys.argsort(dim=-1)
    ordered_values = value_permutation.gather(1, key_order)
    pairs = torch.stack((key_order, ordered_values), dim=-1).reshape(batch, -1)
    query = torch.randint(0, 4, (batch,), generator=generator, device=device)
    target = value_permutation.gather(1, query[:, None]).squeeze(1)
    sequence = torch.cat((pairs, query[:, None], target[:, None]), dim=1)
    return sequence[:, :-1], sequence[:, 1:], target


def associative_branch(
    model: AssociativeMeaningLM,
    x: torch.Tensor,
    ablate_matrix: bool = False,
) -> torch.Tensor:
    state = None
    for position in range(x.size(1) - 1):
        _, _, state, _ = model.step_ids(x[:, position], state)
    if state is None:
        raise AssertionError("empty associative prefix")
    if ablate_matrix:
        state = state.clone()
        state[:, FAST_BITS + PREVIOUS_BITS :] = 0
    logits, _, _, _ = model.step_ids(x[:, -1], state)
    return logits


def train_associative_arm(
    frame_table: torch.Tensor,
    config: g34.CellConfig,
    seed: int,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    model = AssociativeMeaningLM(frame_table, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=g34.LR, weight_decay=g34.WEIGHT_DECAY)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    old_horizon = g34.CREDIT_HORIZON
    g34.CREDIT_HORIZON = 16
    try:
        for _ in range(ASSOCIATIVE_STEPS):
            x, y, target = associative_batch(64, generator, device)
            optimizer.zero_grad(set_to_none=True)
            logits, frame_logits, _ = model(x)
            global_ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            branch_ce = F.cross_entropy(logits[:, -1], target)
            frame_loss = F.softplus(-frame_table[y] * frame_logits).mean()
            loss = global_ce + 4.0 * branch_ce + g34.FRAME_LOSS_WEIGHT * frame_loss
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), g34.MAX_GRAD)
            if not torch.isfinite(gradient).item():
                raise FloatingPointError("non-finite associative gradient")
            optimizer.step()
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if "weight" in name:
                        parameter.clamp_(-1.0, 1.0)
        model.eval()
        evaluation = torch.Generator(device=device).manual_seed(seed + 2)
        x, _, target = associative_batch(1024, evaluation, device)
        with torch.inference_mode():
            branch = associative_branch(model, x, ablate_matrix=False)
            ablated = associative_branch(model, x, ablate_matrix=True)
            prediction = branch.argmax(dim=-1)
            accuracy = float(prediction.eq(target).float().mean().item())
            ablated_accuracy = float(
                ablated.argmax(dim=-1).eq(target).float().mean().item()
            )
            bpc = float(F.cross_entropy(branch, target).item() / math.log(2.0))
    finally:
        g34.CREDIT_HORIZON = old_horizon
    return {
        "accuracy": accuracy,
        "matrix_ablated_accuracy": ablated_accuracy,
        "matrix_ablation_drop": accuracy - ablated_accuracy,
        "branch_bpc": bpc,
        "steps": ASSOCIATIVE_STEPS,
    }


def associative_arena(cache: Path, seed: int, device: torch.device) -> dict:
    with np.load(cache, allow_pickle=True) as stored:
        table = torch.from_numpy(stored["frame_table"].copy()).to(device).float()[:12]
    address_cell = BinaryAssociativeCell(candidate_configs()[1]).to(device)
    addresses = address_cell.address(table)
    if torch.unique(addresses, dim=0).size(0) != table.size(0):
        raise AssertionError("synthetic GLIM parity addresses collide")
    control = train_associative_arm(table, candidate_configs()[0], seed, device)
    candidate = train_associative_arm(table, candidate_configs()[1], seed, device)
    gain = candidate["accuracy"] - control["accuracy"]
    gates = {
        "candidate_accuracy": candidate["accuracy"] >= ASSOCIATIVE_ACCURACY_GATE,
        "accuracy_retention": gain >= ASSOCIATIVE_RELATIVE_GATE,
        "matrix_causal_use": candidate["matrix_ablation_drop"] >= MEMORY_ABLATION_DROP_GATE,
    }
    result = {
        "control": control,
        "candidate": candidate,
        "accuracy_gain": gain,
        "gates": gates,
        "passed": all(gates.values()),
    }
    print(
        "[49-ASSOCIATIVE] "
        f"accuracy={control['accuracy']:.3f}->{candidate['accuracy']:.3f} "
        f"gain={gain:+.3f} ablation-drop={candidate['matrix_ablation_drop']:+.3f} "
        f"passed={result['passed']}"
    )
    return result


def verify_matrix(device: torch.device) -> None:
    torch.manual_seed(49099)
    candidate = BinaryAssociativeCell(candidate_configs()[1]).to(device)
    state = candidate.initial(4, device)
    generator = torch.Generator(device=device).manual_seed(49100)
    read = None
    for _ in range(WINDOW + 4):
        word = torch.randint(
            0, 2, (4, g34.WORD_BITS), generator=generator, device=device
        ).mul(2).sub(1).float()
        state, read, _ = candidate(word, state)
        matrix_start = FAST_BITS + PREVIOUS_BITS
        matrix = state[:, matrix_start : matrix_start + MATRIX_LANES]
        ring = state[:, -RING_BITS:].reshape(-1, WINDOW, MATRIX_LANES)
        if not torch.equal(matrix, ring.sum(dim=1)):
            raise AssertionError("associative matrix differs from exact ring sum")
    if matrix.abs().max().item() > WINDOW or not torch.equal(matrix, matrix.round()):
        raise AssertionError("associative matrix escaped integer bounds")
    if read is None or not torch.all(read.abs() == 1):
        raise AssertionError("associative read escaped binary values")
    print(
        "[VERIFY-49] matrix=sum(last16 mismatch-gated GLIM corrections) PASS "
        f"logical-state={LOGICAL_STATE_BITS} bits ({LOGICAL_STATE_BITS / 8:.0f} bytes)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=49000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    g34.verify_model(device)
    verify_matrix(device)
    if args.self_test:
        return

    associative = associative_arena(args.cache, args.seed + 5000, device)
    if not associative["passed"]:
        payload = {
            "code_version": CODE_VERSION,
            "experiment": g34.EXPERIMENT_NAME,
            "question": g34.EXPERIMENT_QUESTION,
            "synthetic_associative_recall": associative,
            "verdict": "SYNTHETIC_ASSOCIATIVE_DELTA_REJECT",
            "natural_corpus_run": False,
            "packed_execution": {"actual_packed_xnor": 0},
        }
        g34.atomic_json(args.results, payload)
        print("[VERDICT] SYNTHETIC_ASSOCIATIVE_DELTA_REJECT; natural corpus skipped")
        return

    payload = g34.run(args, device)
    payload["synthetic_associative_recall"] = associative
    payload["associative_delta_state"] = {
        "window": WINDOW,
        "key_bits": KEY_BITS,
        "value_bits": VALUE_BITS,
        "matrix_lanes": MATRIX_LANES,
        "update": "matrix += mismatched key-value correction - expired correction",
        "logical_state_bits_per_stream": LOGICAL_STATE_BITS,
        "logical_state_bytes_per_stream": math.ceil(LOGICAL_STATE_BITS / 8),
        "growing_kv_cache": False,
        "softmax": False,
        "decay": False,
        "actual_packed_xnor": 0,
    }
    g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
