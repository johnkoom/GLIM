#!/usr/bin/env python3
"""GLIM3_68: causal read-before-write binary fast weight.

Question:
    Is GLIM3_51's associative ceiling caused by contaminating retrieval with
    the current query's write before reading the existing memory?
Invariant:
    Binary recurrence, shared learned addresses, exact 16-event sliding matrix,
    value path, state size, parameters, eligible operations, data, and training
    schedule are identical.
Branch:
    Control retrieves from matrix-after-current-write. Candidate retrieves from
    matrix-before-current-write, then commits the identical next matrix.
Gate:
    Candidate recall >= 0.75, gain >= 0.03, matrix ablation drop >= 0.30 on two
    independent seeds. Failure closes this causal-order repair before language.
Claim boundary:
    The integer matrix is simulated in PyTorch and learned binary projections
    use float-gradient scaffolding. Executed packed XNOR remains zero.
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
import GLIM3_51_LOCAL_CONTEXT_BOUND_BINARY_FAST_WEIGHT as g51


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_68_local_causal_read_before_write_results.json"
CODE_VERSION = "GLIM3_68_LOCAL_CAUSAL_READ_BEFORE_WRITE_V1"

ASSOCIATIVE_STEPS = 500
ACCURACY_GATE = 0.75
GAIN_GATE = 0.03
ABLATION_DROP_GATE = 0.30


class CausalAssociativeCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.fast_current = g34.BinaryLinear(g34.WORD_BITS, g51.FAST_BITS)
        self.fast_memory = g34.BinaryLinear(g51.FAST_BITS, g51.FAST_BITS)
        self.fast_delta = g34.BinaryLinear(g34.WORD_BITS, g51.FAST_BITS)
        self.fast_direction = g34.BinaryLinear(g34.WORD_BITS, g51.FAST_BITS)
        self.address = g34.BinaryLinear(g51.FAST_BITS, g51.KEY_BITS)
        self.value = g34.BinaryLinear(g34.WORD_BITS, g51.VALUE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        fast = torch.ones(batch, g51.FAST_BITS, device=device)
        matrix = torch.zeros(batch, g51.MATRIX_LANES, device=device)
        ring = torch.zeros(batch, g51.RING_BITS, device=device)
        return torch.cat((fast, matrix, ring), dim=-1)

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        fast, flat_matrix, flat_ring = state.split(
            (g51.FAST_BITS, g51.MATRIX_LANES, g51.RING_BITS), dim=-1
        )
        matrix = flat_matrix.reshape(-1, g51.KEY_BITS, g51.VALUE_BITS)
        ring = flat_ring.reshape(-1, g51.WINDOW, g51.MATRIX_LANES)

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

        write_key = g34.hard_sign(self.address(fast))
        read_query = g34.hard_sign(self.address(fast_next))
        value = g34.hard_sign(self.value(word))
        association = g34.binary_product(
            write_key.unsqueeze(-1), value.unsqueeze(-2)
        ).reshape(-1, g51.MATRIX_LANES)
        outgoing = ring[:, -1]
        next_ring = torch.cat((association[:, None], ring[:, :-1]), dim=1)
        next_matrix_flat = g51.integer_ste(
            flat_matrix + association - outgoing
        )
        next_matrix = next_matrix_flat.reshape(
            -1, g51.KEY_BITS, g51.VALUE_BITS
        )

        read_matrix = matrix if self.config.error_read else next_matrix
        retrieved_score = torch.bmm(
            read_query.unsqueeze(1), read_matrix
        ).squeeze(1)
        retrieved = g34.hard_sign(retrieved_score)
        confidence = g51.confidence_plane(retrieved_score)
        context_bound = g34.binary_product(
            fast_next[:, : g51.VALUE_BITS], retrieved
        )
        read = torch.cat(
            (fast_next, retrieved, confidence, context_bound), dim=-1
        )
        next_state = torch.cat(
            (fast_next, next_matrix_flat, next_ring.reshape(-1, g51.RING_BITS)),
            dim=-1,
        )
        return next_state, read, {
            "relation": relation,
            "error": value,
            "key": write_key,
            "query": read_query,
            "retrieved_score": retrieved_score,
            "read_before_write": self.config.error_read,
            "matrix_mean_abs": next_matrix_flat.abs().mean(),
            "matrix_saturation": (
                next_matrix_flat.abs() >= g51.WINDOW
            ).float().mean(),
        }

    def eligible_ops(self) -> int:
        fast_ops = (
            3 * g34.WORD_BITS * g51.FAST_BITS
            + g51.FAST_BITS * g51.FAST_BITS
        )
        projections = (
            g51.FAST_BITS * g51.KEY_BITS
            + g34.WORD_BITS * g51.VALUE_BITS
        )
        query_ops = g51.KEY_BITS * g51.VALUE_BITS
        return fast_ops + projections + query_ops + g51.VALUE_BITS


class CausalAssociativeMeaningLM(g51.BASE_MODEL):
    def __init__(self, frame_table: torch.Tensor, config: g34.CellConfig) -> None:
        super().__init__(frame_table, config)
        self.output = g34.BinaryLinear(g51.READ_BITS, g34.FRAME_BITS)

    def eligible_xnor_ops(self) -> int:
        return (
            int(self.cell.eligible_ops())
            + g51.READ_BITS * g34.FRAME_BITS
            + self.frame_table.size(0) * g34.FRAME_BITS
        )


def build_cell(config: g34.CellConfig) -> CausalAssociativeCell:
    if config.name == "direct_xnor" or config.family == "causal_fast_weight":
        return CausalAssociativeCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "causal_fast_weight",
            rotation=1,
            error_read=False,
        ),
        g34.CellConfig(
            "causal_read_before_write",
            "causal_fast_weight",
            rotation=1,
            error_read=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = g51.SIMULATOR_LANES
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_68_LOCAL_CAUSAL_READ_BEFORE_WRITE"
    g34.EXPERIMENT_QUESTION = (
        "Does reading exact binary associative memory before the current write "
        "remove query self-interference?"
    )
    g34.VERDICT_HEADER = "GLIM3 68 - CAUSAL READ-BEFORE-WRITE VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g34.TinyGLIMMeaningLM = CausalAssociativeMeaningLM


def associative_branch(
    model: CausalAssociativeMeaningLM,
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
        state[:, g51.FAST_BITS :] = 0
    logits, _, _, _ = model.step_ids(x[:, -1], state)
    return logits


def train_associative_arm(
    frame_table: torch.Tensor,
    config: g34.CellConfig,
    seed: int,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    model = CausalAssociativeMeaningLM(frame_table, config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=g34.LR, weight_decay=g34.WEIGHT_DECAY
    )
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    old_horizon = g34.CREDIT_HORIZON
    g34.CREDIT_HORIZON = 16
    try:
        for _ in range(ASSOCIATIVE_STEPS):
            x, y, target = g51.associative_batch(64, generator, device)
            optimizer.zero_grad(set_to_none=True)
            logits, frame_logits, _ = model(x)
            global_ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            branch_ce = F.cross_entropy(logits[:, -1], target)
            frame_loss = F.softplus(-frame_table[y] * frame_logits).mean()
            loss = (
                global_ce
                + 4.0 * branch_ce
                + g34.FRAME_LOSS_WEIGHT * frame_loss
            )
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(), g34.MAX_GRAD
            )
            if not torch.isfinite(gradient).item():
                raise FloatingPointError("non-finite associative gradient")
            optimizer.step()
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if "weight" in name:
                        parameter.clamp_(-1.0, 1.0)

        model.eval()
        evaluation = torch.Generator(device=device).manual_seed(seed + 2)
        x, _, target = g51.associative_batch(1024, evaluation, device)
        with torch.inference_mode():
            branch = associative_branch(model, x, ablate_matrix=False)
            ablated = associative_branch(model, x, ablate_matrix=True)
            accuracy = float(branch.argmax(dim=-1).eq(target).float().mean())
            ablated_accuracy = float(
                ablated.argmax(dim=-1).eq(target).float().mean()
            )
            bpc = float(
                F.cross_entropy(branch, target).item() / math.log(2.0)
            )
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
    control = train_associative_arm(
        table, candidate_configs()[0], seed, device
    )
    candidate = train_associative_arm(
        table, candidate_configs()[1], seed, device
    )
    gain = candidate["accuracy"] - control["accuracy"]
    gates = {
        "candidate_accuracy": candidate["accuracy"] >= ACCURACY_GATE,
        "accuracy_gain": gain >= GAIN_GATE,
        "matrix_causal_use": (
            candidate["matrix_ablation_drop"] >= ABLATION_DROP_GATE
        ),
    }
    result = {
        "control": control,
        "candidate": candidate,
        "accuracy_gain": gain,
        "gates": gates,
        "passed": all(gates.values()),
    }
    print(
        "[68-ASSOCIATIVE] "
        f"accuracy={control['accuracy']:.3f}->{candidate['accuracy']:.3f} "
        f"gain={gain:+.3f} "
        f"ablation={candidate['matrix_ablation_drop']:+.3f} "
        f"passed={result['passed']}"
    )
    return result


def verify_causal_order(device: torch.device) -> None:
    torch.manual_seed(68099)
    control = CausalAssociativeCell(candidate_configs()[0]).to(device)
    candidate = CausalAssociativeCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible operations")

    generator = torch.Generator(device=device).manual_seed(68100)
    state = candidate.initial(8, device)
    for _ in range(5):
        word = torch.randint(
            0, 2, (8, g34.WORD_BITS), generator=generator, device=device
        ).mul(2).sub(1).float()
        state, _, _ = candidate(word, state)
    word = torch.randint(
        0, 2, (8, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    control_state, _, control_debug = control(word, state)
    candidate_state, _, candidate_debug = candidate(word, state)
    if not torch.equal(control_state, candidate_state):
        raise AssertionError("read order changed committed recurrent state")
    old_matrix = state[
        :, g51.FAST_BITS : g51.FAST_BITS + g51.MATRIX_LANES
    ].reshape(-1, g51.KEY_BITS, g51.VALUE_BITS)
    expected = torch.bmm(
        candidate_debug["query"].unsqueeze(1), old_matrix
    ).squeeze(1)
    if not torch.equal(candidate_debug["retrieved_score"], expected):
        raise AssertionError("candidate did not read the pre-write matrix")
    if torch.equal(
        control_debug["retrieved_score"],
        candidate_debug["retrieved_score"],
    ):
        raise AssertionError("causal-order intervention had no synthetic effect")
    print(
        "[VERIFY-68] matched params/ops/state update and exact pre-write "
        "retrieval PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--seed", type=int, default=68000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_causal_order(device)
    if args.self_test:
        return

    first = associative_arena(args.cache, args.seed + 5000, device)
    second = None
    if first["passed"]:
        second = associative_arena(args.cache, args.seed + 15000, device)
    passed = bool(first["passed"] and second is not None and second["passed"])
    payload = {
        "code_version": CODE_VERSION,
        "experiment": g34.EXPERIMENT_NAME,
        "question": g34.EXPERIMENT_QUESTION,
        "first_seed": first,
        "confirmation_seed": second,
        "verdict": (
            "CAUSAL_READ_ORDER_SYNTHETIC_PASS"
            if passed
            else "CAUSAL_READ_ORDER_REJECT"
        ),
        "natural_corpus_run": False,
        "matched": {
            "parameters": True,
            "state_update": True,
            "eligible_ops": True,
            "only_change": "matrix read before versus after current write",
        },
        "state": {
            "logical_bits": g51.LOGICAL_STATE_BITS,
            "window": g51.WINDOW,
            "growing_cache": False,
        },
        "packed_execution": {"actual_packed_xnor": 0},
    }
    g34.atomic_json(args.results, payload)
    print(f"[VERDICT] {payload['verdict']}")
    print(f"[SAVE] {args.results}")


if __name__ == "__main__":
    main()
