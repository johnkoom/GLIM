#!/usr/bin/env python3
"""One-batch CUDA profile for the fixed GLIM3-700 KPS plate."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import GLIM3_700_KRONECKER_PROGRAM_STATE_BODY_LOCAL as kps
import GLIM3_687_GLIM_TENSOR_PROGRAM_RECURRENCE_LOCAL as common
import GLIM3_683_GTQIM_LOCAL as g683


def main() -> None:
    args = kps.parser().parse_args([])
    train, _, chars, frequency = common.load_data(args.train_chars)
    frames = kps.canonical_frames(chars)
    maps, _ = g683.build_role_maps(chars, frequency)
    model = kps.build_model("TRUE", len(chars), frames, maps, args).cuda().train()
    starts = common.schedule(
        len(train), args.seq_len, args.batch_size, 1, args.seed
    )[0]
    x, y = common.pack(train, starts, args.seq_len, torch.device("cuda"))

    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = F.cross_entropy(model(x).transpose(1, 2), y)
    loss.backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
    ) as profile:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x).transpose(1, 2), y)
        loss.backward()
        torch.cuda.synchronize()
    print(profile.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=25
    ))


if __name__ == "__main__":
    main()
