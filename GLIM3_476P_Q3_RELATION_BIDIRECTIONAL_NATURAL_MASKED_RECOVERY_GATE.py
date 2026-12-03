#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 476P: true bidirectional target-excluded Q3 masked recovery."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

import torch

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_475P_Q3_RELATION_NATURAL_MASKED_RECOVERY_GATE as P475


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_476P_Q3관계_양방향_자연가림복원_직접관문_CARD.md"
OUTPUT = ROOT / "_glim3_476p_local" / "glim3_476p_results.json"
CODE_VERSION = "GLIM3_476P_Q3_RELATION_BIDIRECTIONAL_NATURAL_MASKED_RECOVERY_GATE_V1"


class BidirectionalMaskedRecoveryGLIM(P475.MaskedRecoveryGLIM):
    def masked_recovery(
        self,
        token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        value_ownership_control: bool = False,
        return_parts: bool = False,
    ):
        identity = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](identity, context_mode="full")
        value_source = torch.roll(identity, shifts=1, dims=0) if value_ownership_control else identity
        query_all = self.relation._project_q3(first, self.relation.query_shadow)
        key = self.relation._project_q3(identity, self.relation.key_shadow)
        value = self.relation._project_q3(value_source, self.relation.value_shadow)
        rows = torch.arange(token_ids.size(0), device=token_ids.device)
        heads = torch.arange(G437.HEADS, device=token_ids.device)
        query_positions = target_positions - 1
        query = query_all[rows, :, query_positions, :]
        score = torch.matmul(query.unsqueeze(-2), key.transpose(-2, -1)).squeeze(-2)
        score = score / math.sqrt(G437.HEAD_DIM)
        allowed = torch.ones_like(score, dtype=torch.bool)
        allowed[rows[:, None], heads[None, :], query_positions[:, None]] = False
        allowed[rows[:, None], heads[None, :], target_positions[:, None]] = False
        attention = torch.softmax(score.masked_fill(~allowed, -1e4).float(), dim=-1).to(score.dtype)
        mixed = torch.matmul(attention.unsqueeze(-2), value).squeeze(-2)
        relation_word = self.relation.output(mixed.reshape(token_ids.size(0), G437.RELATION_DIM))
        gate = self.core.importance_word(self.relation.gate_shadow) / 7.0
        selected_first = first[rows, query_positions]
        corrected = self.core.fixed_word(selected_first + 0.5 * gate * relation_word)
        middle = first.clone()
        middle[rows, query_positions] = corrected
        final = self.base.context_layers[1](middle, context_mode="full")
        logits = self.base.score_states(final[rows, query_positions])
        if not return_parts:
            return logits
        return logits, {
            "query": query,
            "key": key,
            "value": value,
            "score": score,
            "attention": attention,
            "allowed": allowed,
            "relation_word": relation_word,
            "corrected": corrected,
            "query_positions": query_positions,
            "target_positions": target_positions,
        }


ORIGINAL_EVALUATE = P475.evaluate_direct
ORIGINAL_DIRECT_GATE = P475.direct_gate


@torch.no_grad()
def evaluate_bidirectional(main, control, data, seq_len, device, started):
    evaluation, xnor, receipt = ORIGINAL_EVALUATE(main, control, data, seq_len, device, started)
    starts = data["val_starts"][: P475.HELDOUT_WINDOWS]
    x, _ = G437.pack(data["val_ids"], starts, seq_len, device)
    corrupted, _, positions, _ = P475.make_natural_corruption(x, starts, 0)
    logits, parts = main.masked_recovery(corrupted, positions, False, True)
    indices = torch.arange(seq_len, device=device).view(1, 1, -1)
    future = indices > positions.view(-1, 1, 1)
    future_mass = parts["attention"].masked_select(future).sum() / parts["attention"].sum()
    future_rolled = corrupted.clone()
    rolled = torch.roll(corrupted, shifts=1, dims=0)
    for row in range(corrupted.size(0)):
        future_rolled[row, positions[row] + 1 :] = rolled[row, positions[row] + 1 :]
    rolled_logits = main.masked_recovery(future_rolled, positions, False)
    evaluation["future_attention_mass_fraction"] = float(future_mass)
    evaluation["future_roll_q3_logit_difference_fraction"] = float(
        (main.core.fixed_word(logits) != main.core.fixed_word(rolled_logits)).float().mean()
    )
    evaluation["future_roll_argmax_difference_fraction"] = float(
        (logits.argmax(-1) != rolled_logits.argmax(-1)).float().mean()
    )
    evaluation["target_excluded_from_attention"] = int(
        torch.count_nonzero(parts["attention"][
            torch.arange(corrupted.size(0), device=device)[:, None],
            torch.arange(G437.HEADS, device=device)[None, :],
            positions[:, None],
        ])
    ) == 0
    return evaluation, xnor, receipt


def direct_gate_bidirectional(data_audit, base_training, main_training, control_training,
                              model_audit, xnor, evaluation, elapsed):
    passed, failures = ORIGINAL_DIRECT_GATE(
        data_audit, base_training, main_training, control_training,
        model_audit, xnor, evaluation, elapsed,
    )
    extra = {
        "target_really_excluded": evaluation["target_excluded_from_attention"] == 1,
        "right_context_attention_active": evaluation["future_attention_mass_fraction"] >= 0.20,
        "right_context_changes_q3_logits": evaluation["future_roll_q3_logit_difference_fraction"] >= 0.20,
        "right_context_changes_argmax": evaluation["future_roll_argmax_difference_fraction"] >= 0.05,
    }
    failures = list(failures) + [name for name, ok in extra.items() if not ok]
    return not failures, failures


def run(self_test: bool):
    originals = {
        "model": P475.MaskedRecoveryGLIM,
        "evaluate": P475.evaluate_direct,
        "direct": P475.direct_gate,
        "card": P475.CARD,
        "output": P475.OUTPUT,
        "version": P475.CODE_VERSION,
    }
    try:
        P475.MaskedRecoveryGLIM = BidirectionalMaskedRecoveryGLIM
        P475.evaluate_direct = evaluate_bidirectional
        P475.direct_gate = direct_gate_bidirectional
        P475.CARD = CARD
        P475.OUTPUT = OUTPUT
        P475.CODE_VERSION = CODE_VERSION
        result = P475.run(self_test)
    finally:
        P475.MaskedRecoveryGLIM = originals["model"]
        P475.evaluate_direct = originals["evaluate"]
        P475.direct_gate = originals["direct"]
        P475.CARD = originals["card"]
        P475.OUTPUT = originals["output"]
        P475.CODE_VERSION = originals["version"]
    if not self_test:
        result["verdict"] = (
            "GLIM3_476P_DIRECT_PASS_BIDIRECTIONAL_MASKED_RECOVERY_NEEDS_CAUSAL_QUALITY_INTEGRATION"
            if result["direct_gate_pass"]
            else "GLIM3_476P_DIRECT_FAIL_CLOSE_BIDIRECTIONAL_MASKED_RECOVERY_TRANSFER"
        )
        result["configuration"].update({
            "true_bidirectional_target_excluded": True,
            "future_information_used_only_in_direct_probe": True,
            "next_token_quality_claim": False,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if args.self_test:
        print("GLIM3_476P_SELF_TEST_PASS")
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
