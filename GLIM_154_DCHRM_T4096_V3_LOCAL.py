#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM154 V3 launcher: exact identity plus one fused residual head call."""
from __future__ import annotations

import sys
from typing import Any

import torch
import torch.nn.functional as F

import GLIM_154_DCHRM_T4096_LOCAL as g154


class FusedDCHRM(g154.DCHRM):
    def read(
        self, hidden: torch.Tensor, state: g154.CarryState
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        active = state.active()
        if not active:
            return torch.zeros_like(hidden, dtype=torch.float32), {
                "levels": 0,
                "slots": 0,
                "strength": float(0.5 * torch.tanh(self.raw_strength.detach())),
            }
        q = F.normalize(self.q_proj(hidden.float()), dim=-1)
        gate_logits = self.level_gate(hidden.float())
        temperature = 1.0 + F.softplus(self.raw_temperature)
        reads: list[torch.Tensor] = []
        gates: list[torch.Tensor] = []
        for level, summary in active:
            k = F.normalize(self.k_proj(summary.keys.float()), dim=-1)
            v = self.v_proj(summary.values.float())
            score = torch.einsum("btd,sd->bts", q, k) * temperature
            score = score + torch.log1p(summary.importance.float()).view(1, 1, -1)
            attention = torch.softmax(score, dim=-1)
            reads.append(torch.einsum("bts,sh->bth", attention, v))
            gates.append(torch.sigmoid(gate_logits[..., level] + self.level_bias[level]))
        stacked = torch.stack(reads, dim=-2)
        gate = torch.stack(gates, dim=-1)
        mixed = (stacked * gate.unsqueeze(-1)).sum(dim=-2)
        mixed = mixed / gate.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.out_proj(mixed), {
            "levels": len(active),
            "slots": state.slots_live(),
            "strength": float(0.5 * torch.tanh(self.raw_strength.detach())),
            "temperature": float(temperature.detach()),
            "gate_mean": float(gate.detach().mean()),
        }


def _run_sidecar_fused(
    sidecar: FusedDCHRM,
    base: torch.Tensor,
    hidden: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    state = g154.CarryState(g154.SLOTS)
    residuals: list[torch.Tensor] = []
    level_sum = 0
    slot_sum = 0
    max_levels = 0
    max_slots = 0
    for left in range(0, g154.CONTEXT, g154.WRITE_BLOCK):
        right = left + g154.WRITE_BLOCK
        block_h = hidden[:, left:right]
        block_base = base[:, left:right]
        block_y = target[:, left:right]
        residual, diag = sidecar.read(block_h, state)
        residuals.append(residual)
        level_sum += int(diag["levels"])
        slot_sum += int(diag["slots"])
        max_levels = max(max_levels, int(diag["levels"]))
        max_slots = max(max_slots, int(diag["slots"]))
        state.add(g154._write_summary(block_h, block_base, block_y))
    residual = torch.cat(residuals, dim=1)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=residual.is_cuda):
        delta = F.linear(residual, sidecar.head.weight, None)
    strength = 0.5 * torch.tanh(sidecar.raw_strength)
    logits = base + strength * delta.float()
    return logits, {
        "mean_active_levels": level_sum / g154.BLOCKS,
        "mean_live_slots": slot_sum / g154.BLOCKS,
        "max_active_levels": max_levels,
        "max_live_slots": max_slots,
        "final_live_slots": state.slots_live(),
    }


g154.DCHRM = FusedDCHRM
g154._run_sidecar = _run_sidecar_fused
g154.CODE_VERSION = "154_FROZEN_XL136_DYNAMIC_CARRY_HRM_T4096_V3_FUSED"
g154.RESULT_PATH = g154.ROOT / "glim_154_dchrm_t4096_v3_results.json"
g154.SMOKE_PATH = g154.ROOT / "glim_154_dchrm_t4096_v3_SMOKE.json"


if __name__ == "__main__":
    g154.main(sys.argv[1:])
