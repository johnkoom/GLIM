#!/usr/bin/env python3
"""GLIM3_67: slot-balanced local predictive credit into binary state.

Question:
    Does local next-GLIM-slot prediction credit make the recurrent binary state
    encode human-use meaning better than the same predictor trained in
    read-only mode?
Invariant:
    Both arms have exactly the same forward recurrence, outputs, parameters,
    prediction head, loss value, optimizer, data, seeds, and horizons.
Branch:
    Candidate prediction loss may update the prior semantic state. Control
    detaches that state, so its predictor learns but cannot reshape recurrence.
Gate:
    Semantic margin and same-suffix pair accuracy must improve without the
    registered BPC/repetition tax, reproduce, and beat permuted GLIM codes.
Claim boundary:
    This tests binary-state credit assignment with float-gradient scaffolding.
    The auxiliary predictor is removed at inference, so it adds no inference
    XNORs. No packed binary kernel or no-BP claim is made.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_67_local_slot_predictive_credit_results.json"
CODE_VERSION = "GLIM3_67_LOCAL_SLOT_PREDICTIVE_CREDIT_V1"
PREDICTIVE_LOSS_WEIGHT = 0.10

SLOT_GROUPS = (
    tuple(range(0, 5)) + (58,),
    tuple(range(5, 21)) + (59,),
    tuple(range(21, 25)) + (60,),
    tuple(range(25, 35)) + (61,),
    tuple(range(35, 40)) + (62,),
    tuple(range(40, 58)) + (63,),
)


class SlotPredictiveCreditCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.content = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.memory = g34.BinaryLinear(g34.STATE_BITS, g34.STATE_BITS)
        self.relation = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.slot_predictors = nn.ModuleList(
            [
                g34.BinaryLinear(g34.STATE_BITS, len(group))
                for group in SLOT_GROUPS
            ]
        )

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    @staticmethod
    def _slot(value: torch.Tensor, group: tuple[int, ...]) -> torch.Tensor:
        index = torch.as_tensor(group, device=value.device, dtype=torch.long)
        return value.index_select(-1, index)

    def _predict_slots(self, state: torch.Tensor) -> list[torch.Tensor]:
        return [predictor(state) for predictor in self.slot_predictors]

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        prediction_state = state if self.config.second_round else state.detach()
        slot_scores = self._predict_slots(prediction_state)
        slot_losses = [
            F.softplus(-self._slot(word, group) * score).mean()
            for group, score in zip(SLOT_GROUPS, slot_scores)
        ]
        predictive_loss = torch.stack(slot_losses).mean()
        predicted_word = g34.hard_sign(torch.cat(slot_scores, dim=-1).detach())

        memory_word = state[:, : g34.WORD_BITS]
        relation = g34.binary_product(
            word, torch.roll(memory_word, self.config.rotation, dims=-1)
        )
        next_state = g34.hard_sign(
            (
                self.content(word)
                + self.memory(state)
                + self.relation(relation)
            )
            / (3.0 ** 0.5)
        )
        return next_state, next_state, {
            "relation": relation,
            "error": g34.binary_product(word, predicted_word),
            "predictive_loss": predictive_loss,
            "slot_predictive_losses": torch.stack(slot_losses),
            "prediction_bit_accuracy": (predicted_word == word).float().mean(),
        }

    def eligible_ops(self) -> int:
        predictor_ops = g34.STATE_BITS * sum(len(group) for group in SLOT_GROUPS)
        return (
            g34.WORD_BITS * g34.STATE_BITS
            + g34.STATE_BITS * g34.STATE_BITS
            + g34.WORD_BITS * g34.STATE_BITS
            + predictor_ops
        )


def build_cell(config: g34.CellConfig) -> SlotPredictiveCreditCell:
    if config.name == "direct_xnor" or config.family == "slot_predictive_credit":
        return SlotPredictiveCreditCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "slot_predictive_credit",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "slot_predictive_credit",
            "slot_predictive_credit",
            rotation=1,
            second_round=True,
        ),
    ]


class PredictiveCreditTinyGLIM(g34.TinyGLIMMeaningLM):
    last_predictive_loss: torch.Tensor | None
    last_slot_predictive_losses: torch.Tensor | None

    def __init__(self, frame_table: torch.Tensor, config: g34.CellConfig) -> None:
        super().__init__(frame_table, config)
        self.last_predictive_loss = None
        self.last_slot_predictive_losses = None

    def forward(
        self,
        token_ids: torch.Tensor,
        state: torch.Tensor | None = None,
        return_states: bool = False,
    ):
        logits = []
        frame_logits = []
        states = []
        predictive_losses = []
        slot_losses = []
        for position in range(token_ids.size(1)):
            vocab, frame, state, debug = self.step_ids(
                token_ids[:, position], state
            )
            logits.append(vocab)
            frame_logits.append(frame)
            predictive_losses.append(debug["predictive_loss"])
            slot_losses.append(debug["slot_predictive_losses"])
            if return_states:
                states.append(state)
            if self.training and (position + 1) % g34.CREDIT_HORIZON == 0:
                state = state.detach()
        self.last_predictive_loss = torch.stack(predictive_losses).mean()
        self.last_slot_predictive_losses = torch.stack(slot_losses).mean(dim=0)
        return (
            torch.stack(logits, dim=1),
            torch.stack(frame_logits, dim=1),
            torch.stack(states, dim=1) if return_states else state,
        )


def predictive_credit_loss_for_batch(
    model: PredictiveCreditTinyGLIM,
    x: torch.Tensor,
    y: torch.Tensor,
):
    vocab_logits, frame_logits, _ = model(x)
    ce = F.cross_entropy(vocab_logits.flatten(0, 1), y.flatten())
    target_frames = model.frame_table[y]
    frame_loss = F.softplus(-target_frames * frame_logits).mean()
    predictive = model.last_predictive_loss
    if predictive is None:
        raise AssertionError("predictive loss was not collected")
    total = (
        ce
        + g34.FRAME_LOSS_WEIGHT * frame_loss
        + PREDICTIVE_LOSS_WEIGHT * predictive
    )
    return total, {
        "ce": float(ce.detach().item()),
        "frame": float(frame_loss.detach().item()),
        "predictive": float(predictive.detach().item()),
    }


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_67_LOCAL_SLOT_PREDICTIVE_CREDIT"
    g34.EXPERIMENT_QUESTION = (
        "Does slot-balanced local GLIM prediction credit reshape binary state "
        "toward human-use meaning without changing inference?"
    )
    g34.VERDICT_HEADER = "GLIM3 67 - SLOT PREDICTIVE CREDIT VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g34.TinyGLIMMeaningLM = PredictiveCreditTinyGLIM
    g34.loss_for_batch = predictive_credit_loss_for_batch


def _gradient_count(module: nn.Module) -> int:
    return sum(
        int(torch.count_nonzero(parameter.grad).item())
        for parameter in module.parameters()
        if parameter.grad is not None
    )


def verify_predictive_credit(device: torch.device) -> None:
    flat = [index for group in SLOT_GROUPS for index in group]
    if sorted(flat) != list(range(g34.WORD_BITS)):
        raise AssertionError("slot groups do not partition the GLIM word")

    torch.manual_seed(67099)
    control = SlotPredictiveCreditCell(candidate_configs()[0]).to(device)
    candidate = SlotPredictiveCreditCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible operations")

    generator = torch.Generator(device=device).manual_seed(67100)
    word = torch.randint(
        0, 2, (32, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    state = torch.randn(32, g34.STATE_BITS, generator=generator, device=device)
    state = g34.hard_sign(state).requires_grad_(True)

    control_next, _, control_debug = control(word, state)
    candidate_next, _, candidate_debug = candidate(word, state)
    if not torch.equal(control_next, candidate_next):
        raise AssertionError("matched forward arms are not bit-exact")
    if not torch.equal(
        control_debug["slot_predictive_losses"],
        candidate_debug["slot_predictive_losses"],
    ):
        raise AssertionError("matched arms changed predictive loss values")

    control.zero_grad(set_to_none=True)
    if state.grad is not None:
        state.grad = None
    control_debug["predictive_loss"].backward()
    if state.grad is not None and torch.count_nonzero(state.grad).item() != 0:
        raise AssertionError("control predictive credit reached recurrent state")
    if _gradient_count(control.slot_predictors) == 0:
        raise AssertionError("control predictor did not learn")

    candidate.zero_grad(set_to_none=True)
    state.grad = None
    _, _, candidate_debug = candidate(word, state)
    candidate_debug["predictive_loss"].backward()
    if state.grad is None or torch.count_nonzero(state.grad).item() == 0:
        raise AssertionError("candidate predictive credit missed recurrent state")
    if _gradient_count(candidate.slot_predictors) == 0:
        raise AssertionError("candidate predictor did not learn")
    print(
        "[VERIFY-67] bit-exact forward, matched params/ops/loss, predictor-only "
        "control credit, and live-state candidate credit PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=67000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_predictive_credit(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["slot_predictive_credit"] = {
            "target": "current reversible 64-bit GLIM word from prior state",
            "slot_balanced": True,
            "control_state_gradient": False,
            "candidate_state_gradient": True,
            "same_forward_function": True,
            "predictive_loss_weight": PREDICTIVE_LOSS_WEIGHT,
            "training_predictor_xnor": g34.STATE_BITS * g34.WORD_BITS,
            "inference_extra_xnor": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
