#!/usr/bin/env python3
"""Persistent resonance restricted to non-exact canonical phase tracks."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL as core
import GLIM4_01_BINARY_RESONANCE_MEMORY_10M_LOCAL as parent
import GLIM4_01_PERSISTENT_RESONANCE_TRACK_10M_LOCAL as track
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DESIGN = ROOT / "GLIM4_01_COUNTERFACTUAL_PERSISTENT_STRUCTURAL_TRACK_10M_사전설계.md"
PARENT_AUDIT = ROOT / "GLIM4_01_PERSISTENT_RESONANCE_COUNTERFACTUAL_10M_AUDIT.json"
PARENT_LOCAL = ROOT / "GLIM4_01_PERSISTENT_RESONANCE_TRACK_10M_LOCAL_CONTROL.json"
TRACK_BITS = 32


def rolling_fraction(value: torch.Tensor) -> torch.Tensor:
    return F.avg_pool1d(
        value.permute(0, 2, 1).to(torch.float32),
        kernel_size=TRACK_BITS,
        stride=1,
    ).permute(0, 2, 1)


class CounterfactualPersistentStructuralTrack(parent.BinaryResonanceMemory):
    def forward(self, bits: torch.Tensor, phases: torch.Tensor):
        hidden = self.encode(bits, phases)
        current_hidden = hidden[:, :, parent.QUERY_START:parent.QUERY_START + parent.SCORE_BITS]
        local_weight = core.hard_sign(self.local_weight) / math.sqrt(float(parent.CHANNELS))
        local = F.conv1d(current_hidden, local_weight, self.local_bias).squeeze(1)
        empty = {
            "mean_valid_candidates": torch.zeros((), device=bits.device),
            "mean_top_similarity": torch.zeros((), device=bits.device),
            "mean_absolute_vote": torch.zeros((), device=bits.device),
        }
        if not self.enabled:
            return 4.0 * torch.tanh(local / 4.0), empty

        extended_start = parent.QUERY_START - TRACK_BITS + 1
        extended_count = parent.SCORE_BITS + TRACK_BITS - 1
        extended_positions = torch.arange(
            extended_start, extended_start + extended_count, device=bits.device,
        )
        distances = torch.arange(
            parent.MINIMUM_DISTANCE, parent.MEMORY_BITS + 1, device=bits.device,
        )
        extended_key_indices = extended_positions[:, None] - distances[None, :]
        gather_index = extended_key_indices.clamp_min(0).unsqueeze(0).expand(bits.shape[0], -1, -1)

        query_weight = core.hard_sign(self.query_weight) / math.sqrt(float(parent.CHANNELS))
        key_weight = core.hard_sign(self.key_weight) / math.sqrt(float(parent.CHANNELS))
        queries = core.hard_sign(F.conv1d(
            hidden[:, :, extended_start:extended_start + extended_count], query_weight,
        ))
        keys = core.hard_sign(F.conv1d(hidden, key_weight))
        raw_scores = torch.einsum("bdq,bdk->bqk", queries, keys) / math.sqrt(float(parent.KEY_BITS))
        gathered_scores = torch.gather(raw_scores, 2, gather_index)
        track_scores = rolling_fraction(gathered_scores)

        decision_phases = torch.cat((phases[:, 1:], phases[:, -1:]), dim=1)
        extended_query_phase = decision_phases[:, extended_positions].unsqueeze(2)
        extended_key_phase = torch.gather(decision_phases, 1, gather_index.reshape(bits.shape[0], -1)).reshape(
            bits.shape[0], extended_count, -1,
        )
        phase_same = extended_query_phase == extended_key_phase
        phase_track_same = rolling_fraction(phase_same) >= (1.0 - 1e-6)

        extended_query_bits = bits[:, extended_positions].unsqueeze(2)
        extended_key_bits = torch.gather(bits, 1, gather_index.reshape(bits.shape[0], -1)).reshape(
            bits.shape[0], extended_count, -1,
        )
        raw_same = extended_query_bits == extended_key_bits
        exact_raw_track = rolling_fraction(raw_same) >= (1.0 - 1e-6)

        query_positions = torch.arange(
            parent.QUERY_START, parent.QUERY_START + parent.SCORE_BITS, device=bits.device,
        )
        key_indices = query_positions[:, None] - distances[None, :]
        full_track = key_indices - TRACK_BITS + 1 >= 0
        valid = full_track.unsqueeze(0) & phase_track_same & ~exact_raw_track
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
            bits, 1, successor_indices.reshape(1, -1).expand(bits.shape[0], -1),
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
    parent.BinaryResonanceMemory = CounterfactualPersistentStructuralTrack
    parent.MEMORY_BITS = 2_048
    parent.WINDOW_BITS = parent.MEMORY_BITS + parent.SCORE_BITS
    parent.QUERY_START = parent.MEMORY_BITS - 1
    parent.CALIBRATION_SLICE = (950_000, 962_500)
    parent.TEST_SLICE = (962_500, 1_000_000)
    parent.DESIGN = DESIGN
    parent.PARENT_FULL = PARENT_AUDIT
    parent.PARENT_LOCAL = PARENT_LOCAL
    parent.main()
    result = json.loads(args.output.read_text(encoding="utf-8"))
    result["schema"] = "GLIM4_01_COUNTERFACTUAL_PERSISTENT_STRUCTURAL_TRACK_10M_V1"
    result["configuration"].update({
        "track_bits": TRACK_BITS,
        "candidate_phase_track_must_match": True,
        "exact_raw_track_excluded": True,
        "candidate_identity": "nonexact_canonical_phase_aligned_constant_offset",
    })
    result["provenance"]["runner_sha256"] = provenance.sha256_file(Path(__file__))
    result["provenance"]["parent_audit_sha256"] = provenance.sha256_file(PARENT_AUDIT)
    result["claim_boundary"] = (
        "10M TRUE nonexact canonical persistent-track/cache-off gate; controls required before scaling"
    )
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
