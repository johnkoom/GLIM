#!/usr/bin/env python3
"""Eval-only: locked T64 30M checkpoint BPC on copy vs novel labels.

Does not retrain. Loads GLIM4_01_TRANSFORMER_T64_SEED40101_FAR_30M.pt and
scores the same 1024 linspace as COPY_NOVEL_BPC. Not a body.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import parse_fields
from GLIM4_01_COPY_NOVEL_BPC_ORACLE_LOCAL import NAMES, echo_label, pack_nlls, word_index
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from GLIM4_01_T64_BOUNDARY_SLICE_LOCAL import position_nlls, space_mask_of
from GLIM4_01_TRANSFORMER_MATCHED_SCALING_LOCAL import TransformerLM, build_legal_map
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713


ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = ROOT / "GLIM4_01_TRANSFORMER_T64_SEED40101_FAR_30M.pt"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_T64_COPY_NOVEL_EVAL_30M.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda:0")
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    space_mask = space_mask_of(chars)
    source_val = np.asarray(payload["val"][: args.val_chars], dtype=np.int32)
    legal_map, _ = build_legal_map(chars)
    validation = legal_map[source_val]
    selected = np.unique(
        np.linspace(1, len(source_val) - 1, min(args.sample_positions, len(source_val) - 1), dtype=np.int64)
    )
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    kind = np.array(
        [int(parse_fields(true_codes[i], int(true_lengths[i]))[0]) for i in range(len(chars))],
        dtype=np.int64,
    )
    labels = np.zeros(len(selected), dtype=np.int8)
    word_idx = np.zeros(len(selected), dtype=np.int8)
    val64 = source_val.astype(np.int64, copy=False)
    for index, pos in enumerate(selected.tolist()):
        i = int(pos)
        labels[index] = echo_label(val64, space_mask, kind, i)
        wi = word_index(val64, space_mask, i)
        word_idx[index] = 4 if wi > 4 else wi
    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = blob["config"]
    model = TransformerLM(
        11172 + 13, int(cfg["context_characters"]), int(cfg["width"]),
        int(cfg["layers"]), int(cfg["heads"]), int(cfg["expansion"]),
    ).to(device)
    model.load_state_dict(blob["state_dict"])
    nlls = position_nlls(model, validation, selected, args.context, device, args.eval_batch_size)
    row = pack_nlls(nlls, labels, word_idx)
    result = {
        "schema": "GLIM4_01_T64_COPY_NOVEL_EVAL_V1",
        "verdict": "ORACLE_T64_COPY_NOVEL_30M",
        "checkpoint": str(args.checkpoint),
        "label_counts": {name: int((labels == code).sum()) for code, name in enumerate(NAMES)},
        "scale_30m": row,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[T64] 30M all={row['bpc']:.4f} far={row['hangul_far_bpc']} "
        f"novel={row['hangul_novel_bpc']} w2_far={row['w2_hangul_far_bpc']} "
        f"w2_novel={row['w2_hangul_novel_bpc']}",
        flush=True,
    )
    print("[VERDICT] ORACLE_T64_COPY_NOVEL_30M", flush=True)


if __name__ == "__main__":
    main()
