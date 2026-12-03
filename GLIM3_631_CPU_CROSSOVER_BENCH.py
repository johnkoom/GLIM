#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Synthetic CPU crossover benchmark for the GLIM3-631 output engine."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

import GLIM3_631_CPU_HIERARCHICAL_LM_LOCAL as g631


REFERENCE_SIZES = np.asarray([360, 244, 724, 39, 92, 689, 15, 259, 11, 36, 19, 60, 13])


def scaled_groups(vocab: int) -> np.ndarray:
    proportions = REFERENCE_SIZES / REFERENCE_SIZES.sum()
    counts = np.maximum(1, np.floor(proportions * vocab).astype(np.int64))
    difference = vocab - int(counts.sum())
    order = np.argsort(-proportions)
    cursor = 0
    while difference != 0:
        group = int(order[cursor % len(order)])
        if difference > 0:
            counts[group] += 1
            difference -= 1
        elif counts[group] > 1:
            counts[group] -= 1
            difference += 1
        cursor += 1
    return np.repeat(np.arange(len(counts), dtype=np.int64), counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="GLIM3_631_CPU_CROSSOVER_BENCH.json")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.manual_seed(631_777)
    configurations = [(2_561, 64), (11_172, 64), (11_172, 256), (65_536, 64)]
    rows = []
    for vocab, rank in configurations:
        groups = scaled_groups(vocab)
        hierarchy = g631.HierarchicalOutputHead(512, rank, vocab, groups)
        dense = g631.DenseOutputHead(512, rank, vocab)
        g631.initialize_dense_from_hierarchy(hierarchy, dense)
        states = torch.randn(1, 64, 512, dtype=torch.float32)
        result = g631.cpu_benchmark(dense, hierarchy, states, args.threads, args.iterations)
        rows.append(
            {
                "vocab": vocab,
                "rank": rank,
                "dense_tokens_per_second": result["torchscript"]["dense"]["tokens_per_second"],
                "padded_tokens_per_second": result["torchscript"]["hierarchical_padded"]["tokens_per_second"],
                "prepacked_tokens_per_second": result["torchscript"]["hierarchical_prepacked"]["tokens_per_second"],
                "padded_speedup": result["torchscript"]["padded_speedup"],
                "prepacked_speedup": result["torchscript"]["prepacked_speedup"],
                "prepacked_leaf_bytes": result["torchscript"]["prepacked_leaf_bytes"],
                "max_group_size": int(np.bincount(groups).max()),
            }
        )
        print(
            f"[631-CROSS] V={vocab:,} R={rank} "
            f"dense={rows[-1]['dense_tokens_per_second']:.0f} "
            f"hier={rows[-1]['prepacked_tokens_per_second']:.0f} "
            f"speedup={rows[-1]['prepacked_speedup']:.2f}x",
            flush=True,
        )
        del hierarchy, dense, states
        gc.collect()
    payload = {
        "experiment": "GLIM3_631_CPU_CROSSOVER_SYNTHETIC_V1",
        "threads": args.threads,
        "iterations": args.iterations,
        "group_proportions_from_real_2561_vocab": REFERENCE_SIZES.tolist(),
        "results": rows,
        "boundary": "head-only synthetic latency; no LM quality claim",
    }
    path = Path(args.output).resolve()
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[631-CROSS-SAVE] {path}")


if __name__ == "__main__":
    main()
