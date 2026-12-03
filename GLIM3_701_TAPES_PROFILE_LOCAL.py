#!/usr/bin/env python3
"""One-step CUDA profiler for GLIM3-701 engineering only."""

from __future__ import annotations

import argparse

import torch

import GLIM3_683_GTQIM_LOCAL as g683
import GLIM3_701_TRIAXIAL_PRIMITIVE_EXECUTION_STATE_LOCAL as tapes


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    args = argparse.Namespace(
        seq_len=128, hidden=512, layers=7, heads=8, basis=8,
        tf_ff=1365, tapes_ff=1712, checkpoint_blocks=False,
    )
    _, _, chars, frequency = tapes.g700.common.load_data(100_000)
    maps, _ = g683.build_role_maps(chars, frequency)
    model = tapes.build_model("TRUE", len(chars), maps, args).cuda().train()
    tokens = torch.arange(256, device="cuda").reshape(2, 128).remainder(len(chars))
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        model(tokens).float().square().mean().backward()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
    ) as profile:
        model.zero_grad(set_to_none=True)
        model(tokens).float().square().mean().backward()
    torch.cuda.synchronize()
    print(profile.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=35
    ))
    print(profile.key_averages().table(
        sort_by="self_cpu_time_total", row_limit=35
    ))


if __name__ == "__main__":
    main()
