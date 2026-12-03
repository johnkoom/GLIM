#!/usr/bin/env python3
"""GLIM3_66: isolated slot-local predictive-error recurrence.

Question:
    Does the structured error between a prior binary semantic state's predicted
    GLIM word and the observed GLIM word improve continuation meaning?
Invariant:
    Corpus, seeds, 128-bit recurrent state, output rule, parameter count,
    eligible operation count, optimizer, and training horizon stay matched.
Branch:
    The candidate injects XNOR(predicted_word, observed_word), partitioned by
    the six GLIM fields. The control injects predicted_word through the same
    slot transforms.
Control:
    Both arms train the same predictor with the same local 64-bit prediction
    loss. Predictor outputs are detached from the language loss, so global CE
    cannot teach or bypass the predictor.
Gate:
    The candidate must improve semantic margin and pair accuracy without the
    registered BPC/repetition tax, reproduce on a fresh seed, and beat an
    equal-size permuted-code control.
Claim boundary:
    Float backpropagation remains search scaffolding. XNOR counts are eligible
    operations only; no packed binary kernel is executed here.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_66_local_slot_prediction_error_results.json"
CODE_VERSION = "GLIM3_66_LOCAL_SLOT_PREDICTION_ERROR_V1"
SLOT_SCALE = 0.25
PREDICTIVE_LOSS_WEIGHT = 0.10

SLOT_GROUPS = (
    tuple(range(0, 5)) + (58,),
    tuple(range(5, 21)) + (59,),
    tuple(range(21, 25)) + (60,),
    tuple(range(25, 35)) + (61,),
    tuple(range(35, 40)) + (62,),
    tuple(range(40, 58)) + (63,),
)


class SlotPredictionErrorCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.content = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.memory = g34.BinaryLinear(g34.STATE_BITS, g34.STATE_BITS)
        self.direct_relation = g34.BinaryLinear(
            g34.WORD_BITS, g34.STATE_BITS
        )
        self.predict = g34.BinaryLinear(g34.STATE_BITS, g34.WORD_BITS)
        self.slot_transforms = nn.ModuleList(
            [
                g34.BinaryLinear(len(group), 2 * len(group))
                for group in SLOT_GROUPS
            ]
        )

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    @staticmethod
    def _slot(value: torch.Tensor, group: tuple[int, ...]) -> torch.Tensor:
        index = torch.as_tensor(group, device=value.device, dtype=torch.long)
        return value.index_select(-1, index)

    def _slot_message(self, source: torch.Tensor) -> torch.Tensor:
        messages = []
        for group, transform in zip(SLOT_GROUPS, self.slot_transforms):
            messages.append(g34.hard_sign(transform(self._slot(source, group))))
        message = torch.cat(messages, dim=-1)
        if message.size(-1) != g34.STATE_BITS:
            raise AssertionError("slot message no longer fills semantic state")
        return message

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        memory_word = state[:, : g34.WORD_BITS]
        relation = g34.binary_product(word, memory_word)

        # The predictor has local responsibility only. Its input and hard
        # prediction are detached from global language-loss credit assignment.
        prediction_score = self.predict(state.detach())
        predicted_word = g34.hard_sign(prediction_score.detach())
        prediction_error = g34.binary_product(word, predicted_word)
        source = prediction_error if self.config.second_round else predicted_word
        slot_message = self._slot_message(source)

        divisor = math.sqrt(3.0 + SLOT_SCALE * SLOT_SCALE)
        next_state = g34.hard_sign(
            (
                self.content(word)
                + self.memory(state)
                + self.direct_relation(relation)
                + SLOT_SCALE * slot_message
            )
            / divisor
        )
        predictive_loss = F.softplus(-word * prediction_score).mean()
        return next_state, next_state, {
            "relation": relation,
            "error": prediction_error,
            "predictive_loss": predictive_loss,
            "prediction_bit_accuracy": (predicted_word == word).float().mean(),
            "slot_message_positive": (slot_message > 0).float().mean(),
        }

    def eligible_ops(self) -> int:
        slot_ops = sum(2 * len(group) ** 2 for group in SLOT_GROUPS)
        return (
            2 * g34.WORD_BITS * g34.STATE_BITS
            + g34.STATE_BITS * g34.STATE_BITS
            + g34.STATE_BITS * g34.WORD_BITS
            + slot_ops
        )


def build_cell(config: g34.CellConfig) -> SlotPredictionErrorCell:
    if config.name == "direct_xnor" or config.family == "slot_prediction_error":
        return SlotPredictionErrorCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "slot_prediction_error",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "slot_prediction_error",
            "slot_prediction_error",
            rotation=1,
            second_round=True,
        ),
    ]


class PredictiveTinyGLIM(g34.TinyGLIMMeaningLM):
    last_predictive_loss: torch.Tensor | None

    def __init__(self, frame_table: torch.Tensor, config: g34.CellConfig) -> None:
        super().__init__(frame_table, config)
        self.last_predictive_loss = None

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
        for position in range(token_ids.size(1)):
            vocab, frame, state, debug = self.step_ids(
                token_ids[:, position], state
            )
            logits.append(vocab)
            frame_logits.append(frame)
            predictive_losses.append(debug["predictive_loss"])
            if return_states:
                states.append(state)
            if self.training and (position + 1) % g34.CREDIT_HORIZON == 0:
                state = state.detach()
        self.last_predictive_loss = torch.stack(predictive_losses).mean()
        return (
            torch.stack(logits, dim=1),
            torch.stack(frame_logits, dim=1),
            torch.stack(states, dim=1) if return_states else state,
        )


def predictive_loss_for_batch(
    model: PredictiveTinyGLIM,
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
    g34.EXPERIMENT_NAME = "GLIM3_66_LOCAL_SLOT_PREDICTION_ERROR"
    g34.EXPERIMENT_QUESTION = (
        "Does isolated GLIM-slot prediction error improve binary continuation "
        "meaning over a matched prediction-source control?"
    )
    g34.VERDICT_HEADER = "GLIM3 66 - SLOT PREDICTION ERROR VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g34.TinyGLIMMeaningLM = PredictiveTinyGLIM
    g34.loss_for_batch = predictive_loss_for_batch


def verify_predictive_error_formula(device: torch.device) -> None:
    flat = [index for group in SLOT_GROUPS for index in group]
    if sorted(flat) != list(range(g34.WORD_BITS)):
        raise AssertionError("slot groups do not partition the GLIM word")
    slot_ops = sum(2 * len(group) ** 2 for group in SLOT_GROUPS)
    if slot_ops != 1_736:
        raise AssertionError("registered slot operation count changed")

    torch.manual_seed(66099)
    control = SlotPredictionErrorCell(candidate_configs()[0]).to(device)
    candidate = SlotPredictionErrorCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible operations")

    generator = torch.Generator(device=device).manual_seed(66100)
    word = torch.randint(
        0, 2, (32, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    state = candidate.initial(32, device)
    next_state, read, debug = candidate(word, state)
    if not torch.equal(next_state, read) or not torch.all(next_state.abs() == 1):
        raise AssertionError("predictive-error recurrence escaped bipolar state")
    if not torch.isfinite(debug["predictive_loss"]).item():
        raise AssertionError("predictive loss is not finite")

    candidate.zero_grad(set_to_none=True)
    next_state.mean().backward()
    leaked = candidate.predict.weight.grad
    if leaked is not None and torch.count_nonzero(leaked).item() != 0:
        raise AssertionError("language path leaked gradient into local predictor")

    candidate.zero_grad(set_to_none=True)
    _, _, debug = candidate(word, state)
    debug["predictive_loss"].backward()
    local_gradient = candidate.predict.weight.grad
    if local_gradient is None or not torch.isfinite(local_gradient).all():
        raise AssertionError("local predictor did not receive its own gradient")
    if torch.count_nonzero(local_gradient).item() == 0:
        raise AssertionError("local predictor gradient is identically zero")
    print(
        "[VERIFY-66] matched params/ops, exact slot partition, bipolar state, "
        "and isolated local predictor credit PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=66000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_predictive_error_formula(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["slot_prediction_error"] = {
            "formula": "E_t = XNOR(sign(W_pred H_(t-1)), GLIM_t)",
            "control_source": "predicted GLIM word",
            "candidate_source": "slot-local prediction error",
            "predictor_credit": "local 64-bit word prediction only",
            "predictor_detached_from_language_loss": True,
            "slot_scale": SLOT_SCALE,
            "predictive_loss_weight": PREDICTIVE_LOSS_WEIGHT,
            "state_bits": g34.STATE_BITS,
            "slot_projection_xnor": 1_736,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
