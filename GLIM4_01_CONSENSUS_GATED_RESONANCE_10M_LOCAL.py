#!/usr/bin/env python3
"""Hard 75-percent XNOR consensus gate for GLIM binary resonance."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

import GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL as core
import GLIM4_01_BINARY_RESONANCE_MEMORY_10M_LOCAL as parent
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DESIGN = ROOT / "GLIM4_01_CONSENSUS_GATED_RESONANCE_10M_사전설계.md"
PARENT_RESONANCE = ROOT / "GLIM4_01_BINARY_RESONANCE_MEMORY_2048_10M_RESONANCE.json"
PARENT_LOCAL = ROOT / "GLIM4_01_BINARY_RESONANCE_MEMORY_2048_10M_LOCAL_CONTROL.json"
MATCH_THRESHOLD = 24


class ConsensusBinaryResonanceMemory(parent.BinaryResonanceMemory):
    def forward(self, bits: torch.Tensor, phases: torch.Tensor):
        hidden = self.encode(bits, phases)
        query_hidden = hidden[:, :, parent.QUERY_START:parent.QUERY_START + parent.SCORE_BITS]
        local_weight = core.hard_sign(self.local_weight) / math.sqrt(float(parent.CHANNELS))
        local = torch.nn.functional.conv1d(query_hidden, local_weight, self.local_bias).squeeze(1)
        audit = {
            "mean_valid_candidates": torch.zeros((), device=bits.device),
            "mean_top_similarity": torch.zeros((), device=bits.device),
            "mean_absolute_vote": torch.zeros((), device=bits.device),
        }
        if not self.enabled:
            return 4.0 * torch.tanh(local / 4.0), audit
        query_weight = core.hard_sign(self.query_weight) / math.sqrt(float(parent.CHANNELS))
        key_weight = core.hard_sign(self.key_weight) / math.sqrt(float(parent.CHANNELS))
        queries = core.hard_sign(torch.nn.functional.conv1d(query_hidden, query_weight))
        keys = core.hard_sign(torch.nn.functional.conv1d(hidden, key_weight))
        scores = torch.einsum("bdq,bdk->bqk", queries, keys) / math.sqrt(float(parent.KEY_BITS))
        query_positions = torch.arange(
            parent.QUERY_START, parent.QUERY_START + parent.SCORE_BITS, device=bits.device,
        ).view(1, parent.SCORE_BITS, 1)
        key_positions = torch.arange(parent.WINDOW_BITS, device=bits.device).view(1, 1, parent.WINDOW_BITS)
        distance = query_positions - key_positions
        decision_phases = torch.cat((phases[:, 1:], phases[:, -1:]), dim=1)
        query_phase = decision_phases[:, parent.QUERY_START:parent.QUERY_START + parent.SCORE_BITS].unsqueeze(2)
        valid = (
            (distance >= parent.MINIMUM_DISTANCE)
            & (distance <= parent.MEMORY_BITS)
            & (query_phase == decision_phases.unsqueeze(1))
        )
        masked_scores = scores.masked_fill(~valid, -1.0e4)
        soft = torch.softmax(masked_scores, dim=-1)
        top_values, top_indices = torch.topk(masked_scores, parent.TOP_K, dim=-1)
        top_valid = top_values > -1.0e3
        hard = torch.zeros_like(scores)
        hard.scatter_(2, top_indices, top_valid.to(scores.dtype))
        hard = hard / hard.sum(dim=-1, keepdim=True).clamp_min(1.0)
        any_valid = valid.any(dim=-1, keepdim=True).to(scores.dtype)
        weights = (soft + (hard - soft).detach()) * any_valid
        successor = torch.cat((bits[:, 1:], bits[:, -1:]), dim=1).mul(2.0).sub(1.0)
        vote = torch.einsum("bqk,bk->bq", weights, successor)
        top_match_count = (top_values[:, :, 0] * math.sqrt(float(parent.KEY_BITS)) + parent.KEY_BITS) / 2.0
        hard_gate = (top_match_count >= MATCH_THRESHOLD).to(scores.dtype)
        soft_gate = torch.sigmoid((top_match_count - MATCH_THRESHOLD) / 2.0)
        gate = soft_gate + (hard_gate - soft_gate).detach()
        gated_vote = vote * gate
        residual = local + self.cache_gain * gated_vote
        audit = {
            "mean_valid_candidates": valid.sum(dim=-1).float().mean(),
            "mean_top_similarity": torch.where(
                any_valid.squeeze(-1) > 0,
                top_values[:, :, 0] / math.sqrt(float(parent.KEY_BITS)),
                torch.zeros_like(top_values[:, :, 0]),
            ).mean(),
            "mean_absolute_vote": gated_vote.abs().mean(),
        }
        return 4.0 * torch.tanh(residual / 4.0), audit


def main() -> None:
    args = parent.parse_args()
    parent.BinaryResonanceMemory = ConsensusBinaryResonanceMemory
    parent.MEMORY_BITS = 2_048
    parent.WINDOW_BITS = parent.MEMORY_BITS + parent.SCORE_BITS
    parent.QUERY_START = parent.MEMORY_BITS - 1
    parent.CALIBRATION_SLICE = (825_000, 837_500)
    parent.TEST_SLICE = (837_500, 887_500)
    parent.DESIGN = DESIGN
    parent.PARENT_FULL = PARENT_RESONANCE
    parent.PARENT_LOCAL = PARENT_LOCAL
    parent.main()
    result = json.loads(args.output.read_text(encoding="utf-8"))
    result["schema"] = "GLIM4_01_CONSENSUS_GATED_RESONANCE_10M_V1"
    result["configuration"]["xnor_match_threshold"] = MATCH_THRESHOLD
    result["configuration"]["xnor_match_fraction"] = MATCH_THRESHOLD / parent.KEY_BITS
    result["provenance"]["runner_sha256"] = provenance.sha256_file(Path(__file__))
    result["provenance"]["parent_resonance_sha256"] = provenance.sha256_file(PARENT_RESONANCE)
    result["provenance"]["parent_local_control_sha256"] = provenance.sha256_file(PARENT_LOCAL)
    result["claim_boundary"] = (
        "10M TRUE consensus-gated resonance/cache-off gate; no controls/40M/packed-speed/model victory claim"
    )
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
