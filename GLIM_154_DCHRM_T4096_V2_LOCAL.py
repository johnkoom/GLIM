#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM154 V2 launcher: BF16-exact step-zero identity repair."""
from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

import GLIM_154_DCHRM_T4096_LOCAL as g154


class IdentitySafeDCHRM(g154.DCHRM):
    def query(
        self, hidden: torch.Tensor, state: g154.CarryState
    ) -> tuple[torch.Tensor, dict[str, object]]:
        # Recreate the frozen body's head call under the same autocast contract.
        # h was returned as FP32 but contains the exact post-stack values.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=hidden.is_cuda):
            base_logits = self.head(hidden)
        base_logits = base_logits.float()
        active = state.active()
        if not active:
            return base_logits, {"levels": 0, "slots": 0, "strength": 0.0}

        q = F.normalize(self.q_proj(hidden.float()), dim=-1)
        level_out: list[torch.Tensor] = []
        level_gates: list[torch.Tensor] = []
        gate_logits = self.level_gate(hidden.float())
        temperature = 1.0 + F.softplus(self.raw_temperature)
        for level, summary in active:
            k = F.normalize(self.k_proj(summary.keys.float()), dim=-1)
            v = self.v_proj(summary.values.float())
            score = torch.einsum("btd,sd->bts", q, k) * temperature
            score = score + torch.log1p(summary.importance.float()).view(1, 1, -1)
            attention = torch.softmax(score, dim=-1)
            read = torch.einsum("bts,sh->bth", attention, v)
            gate = torch.sigmoid(gate_logits[..., level] + self.level_bias[level])
            level_out.append(read)
            level_gates.append(gate)

        stacked = torch.stack(level_out, dim=-2)
        gates = torch.stack(level_gates, dim=-1)
        mixed = (stacked * gates.unsqueeze(-1)).sum(dim=-2)
        mixed = mixed / gates.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        residual = self.out_proj(mixed)
        strength = 0.5 * torch.tanh(self.raw_strength)
        logits = base_logits + strength * F.linear(residual, self.head.weight, None)
        return logits, {
            "levels": len(active),
            "slots": state.slots_live(),
            "strength": float(strength.detach()),
            "temperature": float(temperature.detach()),
            "gate_mean": float(gates.detach().mean()),
        }


g154.DCHRM = IdentitySafeDCHRM
g154.CODE_VERSION = "154_FROZEN_XL136_DYNAMIC_CARRY_HRM_T4096_V2_IDENTITY_SAFE"
g154.RESULT_PATH = g154.ROOT / "glim_154_dchrm_t4096_v2_results.json"
g154.SMOKE_PATH = g154.ROOT / "glim_154_dchrm_t4096_v2_SMOKE.json"


if __name__ == "__main__":
    g154.main(sys.argv[1:])
