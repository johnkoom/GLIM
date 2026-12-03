#!/usr/bin/env python3
"""Persistent diagonal-offset resonance over the executable GLIM bit stream."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL as core
import GLIM4_01_BINARY_RESONANCE_MEMORY_10M_LOCAL as parent
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DESIGN = ROOT / "GLIM4_01_PERSISTENT_RESONANCE_TRACK_10M_사전설계.md"
PARENT_RESONANCE = ROOT / "GLIM4_01_CONSENSUS_GATED_RESONANCE_10M_RESONANCE.json"
PARENT_LOCAL = ROOT / "GLIM4_01_CONSENSUS_GATED_RESONANCE_10M_LOCAL_CONTROL.json"
TRACK_BITS = 32


class PersistentResonanceTrack(parent.BinaryResonanceMemory):
    """Select a causal displacement only after it resonates for a full GLIM word."""

    def forward(self, bits: torch.Tensor, phases: torch.Tensor):
        hidden = self.encode(bits, phases)
        current_hidden = hidden[:, :, parent.QUERY_START:parent.QUERY_START + parent.SCORE_BITS]
        local_weight = core.hard_sign(self.local_weight) / math.sqrt(float(parent.CHANNELS))
        local = F.conv1d(current_hidden, local_weight, self.local_bias).squeeze(1)
        empty_audit = {
            "mean_valid_candidates": torch.zeros((), device=bits.device),
            "mean_top_similarity": torch.zeros((), device=bits.device),
            "mean_absolute_vote": torch.zeros((), device=bits.device),
        }
        if not self.enabled:
            return 4.0 * torch.tanh(local / 4.0), empty_audit

        extended_start = parent.QUERY_START - TRACK_BITS + 1
        extended_count = parent.SCORE_BITS + TRACK_BITS - 1
        query_hidden = hidden[:, :, extended_start:extended_start + extended_count]
        query_weight = core.hard_sign(self.query_weight) / math.sqrt(float(parent.CHANNELS))
        key_weight = core.hard_sign(self.key_weight) / math.sqrt(float(parent.CHANNELS))
        queries = core.hard_sign(F.conv1d(query_hidden, query_weight))
        keys = core.hard_sign(F.conv1d(hidden, key_weight))

        # Raw binary resonance for every extended query and stored key.
        raw_scores = torch.einsum("bdq,bdk->bqk", queries, keys) / math.sqrt(float(parent.KEY_BITS))
        distances = torch.arange(
            parent.MINIMUM_DISTANCE, parent.MEMORY_BITS + 1, device=bits.device,
        )
        extended_positions = torch.arange(
            extended_start, extended_start + extended_count, device=bits.device,
        )
        extended_key_indices = extended_positions[:, None] - distances[None, :]
        gathered = torch.gather(
            raw_scores,
            2,
            extended_key_indices.clamp_min(0).unsqueeze(0).expand(bits.shape[0], -1, -1),
        )

        # A distance survives only when it remains resonant while both pointers
        # advance together for one mean-length GLIM executable word.
        track_scores = F.avg_pool1d(
            gathered.permute(0, 2, 1), kernel_size=TRACK_BITS, stride=1,
        ).permute(0, 2, 1)

        query_positions = torch.arange(
            parent.QUERY_START,
            parent.QUERY_START + parent.SCORE_BITS,
            device=bits.device,
        )
        key_indices = query_positions[:, None] - distances[None, :]
        full_track = key_indices - TRACK_BITS + 1 >= 0
        decision_phases = torch.cat((phases[:, 1:], phases[:, -1:]), dim=1)
        query_phase = decision_phases[:, query_positions].unsqueeze(2)
        key_phase = torch.gather(
            decision_phases,
            1,
            key_indices.clamp_min(0).reshape(1, -1).expand(bits.shape[0], -1),
        ).reshape(bits.shape[0], parent.SCORE_BITS, -1)
        valid = full_track.unsqueeze(0) & (query_phase == key_phase)
        masked_scores = track_scores.masked_fill(~valid, -1.0e4)

        soft = torch.softmax(masked_scores, dim=-1)
        top_values, top_indices = torch.topk(masked_scores, parent.TOP_K, dim=-1)
        top_valid = top_values > -1.0e3
        hard = torch.zeros_like(masked_scores)
        hard.scatter_(2, top_indices, top_valid.to(masked_scores.dtype))
        hard = hard / hard.sum(dim=-1, keepdim=True).clamp_min(1.0)
        any_valid = valid.any(dim=-1, keepdim=True).to(masked_scores.dtype)
        weights = (soft + (hard - soft).detach()) * any_valid

        successor_indices = (key_indices + 1).clamp(0, bits.shape[1] - 1)
        successor = torch.gather(
            bits,
            1,
            successor_indices.reshape(1, -1).expand(bits.shape[0], -1),
        ).reshape(bits.shape[0], parent.SCORE_BITS, -1).mul(2.0).sub(1.0)
        vote = (weights * successor).sum(dim=-1)
        residual = local + self.cache_gain * vote
        audit = {
            "mean_valid_candidates": valid.sum(dim=-1).float().mean(),
            "mean_top_similarity": torch.where(
                any_valid.squeeze(-1) > 0,
                top_values[:, :, 0] / math.sqrt(float(parent.KEY_BITS)),
                torch.zeros_like(top_values[:, :, 0]),
            ).mean(),
            "mean_absolute_vote": vote.abs().mean(),
        }
        return 4.0 * torch.tanh(residual / 4.0), audit


def main() -> None:
    args = parent.parse_args()
    parent.BinaryResonanceMemory = PersistentResonanceTrack
    parent.MEMORY_BITS = 2_048
    parent.WINDOW_BITS = parent.MEMORY_BITS + parent.SCORE_BITS
    parent.QUERY_START = parent.MEMORY_BITS - 1
    parent.CALIBRATION_SLICE = (887_500, 900_000)
    parent.TEST_SLICE = (900_000, 950_000)
    parent.DESIGN = DESIGN
    parent.PARENT_FULL = PARENT_RESONANCE
    parent.PARENT_LOCAL = PARENT_LOCAL
    parent.main()
    result = json.loads(args.output.read_text(encoding="utf-8"))
    result["schema"] = "GLIM4_01_PERSISTENT_RESONANCE_TRACK_10M_V1"
    result["configuration"]["track_bits"] = TRACK_BITS
    result["configuration"]["candidate_identity"] = "causal_constant_bit_offset"
    result["configuration"]["candidate_comparisons_per_track"] = TRACK_BITS * parent.KEY_BITS
    result["provenance"]["runner_sha256"] = provenance.sha256_file(Path(__file__))
    result["provenance"]["parent_resonance_sha256"] = provenance.sha256_file(PARENT_RESONANCE)
    result["provenance"]["parent_local_control_sha256"] = provenance.sha256_file(PARENT_LOCAL)
    result["claim_boundary"] = (
        "10M TRUE persistent-offset resonance/cache-off gate; no SHUFFLE/TOKEN/40M/model victory claim"
    )
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
