#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 464P: Q3 relation contributes output evidence without changing state."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_464P_Q3관계_출력증거주의_CARD.md"
OUTPUT = ROOT / "_glim3_464p_local" / "glim3_464p_results.json"
CODE_VERSION = "GLIM3_464P_Q3_RELATION_OUTPUT_EVIDENCE_GATE_V1"


class Q3RelationOutputEvidenceGLIM(G437.JointGLIM):
    def forward(
        self,
        token_ids,
        relation_enabled: bool,
        value_ownership_control: bool = False,
        return_internal: bool = False,
    ):
        identity = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](identity, context_mode="full")
        final = self.base.context_layers[1](first, context_mode="full")
        logits = self.base.score_states(final)
        if relation_enabled:
            _, diagnostics = self.relation(first, value_ownership_control)
            relation_word = diagnostics["relation_word"]
            prototypes = self.base.prototypes()
            evidence = torch.matmul(relation_word, prototypes.transpose(0, 1))
            evidence = evidence / self.core.power_of_two_divisor(G437.DIM)
            logits = logits + 0.125 * evidence
            diagnostics = dict(diagnostics)
            diagnostics["output_evidence"] = evidence
            diagnostics["mid_state_change"] = (relation_word != 0).float().mean()
            diagnostics["finite"] = diagnostics["finite"] & torch.isfinite(logits).all()
        else:
            diagnostics = {
                "relation": None,
                "relation_word": torch.zeros_like(first),
                "gate": torch.zeros(G437.DIM, device=first.device),
                "selected_fraction": torch.zeros((), device=first.device),
                "mid_state_change": torch.zeros((), device=first.device),
                "finite": torch.isfinite(logits).all(),
                "output_evidence": torch.zeros_like(logits),
            }
        if return_internal:
            return logits, first, diagnostics["relation_word"], final, diagnostics
        return logits


@torch.no_grad()
def output_activation_audit(models, data, seq_len, device, started):
    for model in models.values():
        model.eval()
    selected_sum = gate_sum = message_nonzero = 0.0
    message_main_control = message_main_anchor = 0
    argmax_main_control = argmax_main_anchor = 0
    message_count = token_count = batches = 0
    for offset in range(0, len(data["val_starts"]), G437.BATCH_SIZE):
        if time.perf_counter() - started > G437.DEADLINE_SECONDS:
            raise G437.GateError("deadline exceeded in output activation audit")
        starts = data["val_starts"][offset : offset + G437.BATCH_SIZE]
        x, _ = G437.pack(data["val_ids"], starts, seq_len, device)
        main = models["main"](x, True, False, True)
        main_off = models["main"](x, False, False, True)
        control = models["control"](x, True, True, True)
        anchor = models["anchor"](x, False, False, True)
        main_logits, _, main_message, main_final, diag = main
        _, _, _, main_off_final, _ = main_off
        control_logits, _, control_message, control_final, _ = control
        anchor_logits, _, anchor_message, anchor_final, _ = anchor
        if torch.count_nonzero(main_final != main_off_final):
            raise G437.GateError("output evidence changed the standard state")
        selected_sum += float(diag["selected_fraction"])
        gate_sum += float((diag["gate"] > 0).float().mean())
        message_nonzero += float((main_message != 0).float().mean())
        message_main_control += int(torch.count_nonzero(main_message != control_message))
        message_main_anchor += int(torch.count_nonzero(main_message != anchor_message))
        argmax_main_control += int(torch.count_nonzero(main_logits.argmax(-1) != control_logits.argmax(-1)))
        argmax_main_anchor += int(torch.count_nonzero(main_logits.argmax(-1) != anchor_logits.argmax(-1)))
        message_count += int(main_message.numel())
        token_count += int(main_logits.shape[0] * main_logits.shape[1])
        batches += 1
    return {
        "selected_one_fraction": selected_sum / max(batches, 1),
        "nonzero_gate_channel_fraction": gate_sum / max(batches, 1),
        "mid_q3_state_change_fraction": message_nonzero / max(batches, 1),
        "main_control_final_q3_difference_fraction": message_main_control / max(message_count, 1),
        "main_anchor_final_q3_difference_fraction": message_main_anchor / max(message_count, 1),
        "main_control_argmax_difference_fraction": argmax_main_control / max(token_count, 1),
        "main_anchor_argmax_difference_fraction": argmax_main_anchor / max(token_count, 1),
        "standard_state_exact_across_arms": True,
    }


def output_direct_gate(activation, xnor, training):
    checks = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": xnor["qkv_q3_mismatches"] == 0,
        "causal_exact": xnor["causal_mask_nonzero_values"] == 0,
        "rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "multi_source_active": xnor["multi_source_query_fraction"] >= 0.20,
        "finite": xnor["nonfinite_values"] == 0,
        "standard_state_exact": activation["standard_state_exact_across_arms"],
        "message_active": activation["mid_q3_state_change_fraction"] >= 0.05,
        "ownership_changes_message": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "qkv_signs_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


def run(self_test: bool):
    originals = {
        "model": G437.JointGLIM,
        "activation": G437.activation_audit,
        "direct": G460.q3_direct_gate,
        "card": G460.CARD,
        "output": G460.OUTPUT,
        "version": G460.CODE_VERSION,
    }
    try:
        G437.JointGLIM = Q3RelationOutputEvidenceGLIM
        G437.activation_audit = output_activation_audit
        G460.q3_direct_gate = output_direct_gate
        G460.CARD = CARD
        G460.OUTPUT = OUTPUT
        G460.CODE_VERSION = CODE_VERSION
        result = G460.run(self_test)
    finally:
        G437.JointGLIM = originals["model"]
        G437.activation_audit = originals["activation"]
        G460.q3_direct_gate = originals["direct"]
        G460.CARD = originals["card"]
        G460.OUTPUT = originals["output"]
        G460.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_460P_SELF_TEST_PASS": "GLIM3_464P_SELF_TEST_PASS",
        "GLIM3_460P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_464P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_460P_QUALITY_FAIL_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_464P_QUALITY_FAIL_CLOSE_Q3_OUTPUT_EVIDENCE",
        "GLIM3_460P_NO_SCORE_STOP_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_464P_NO_SCORE_STOP_CLOSE_Q3_OUTPUT_EVIDENCE",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "standard_state_exact_preserved": True,
            "q3_relation_output_evidence_only": True,
            "output_evidence_scale": "1/8",
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin Q3 relation output-evidence scout with exact standard state and float "
            "attention softmax; no repetition, independent, packed, or official promotion yet"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print(result["verdict"] if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
