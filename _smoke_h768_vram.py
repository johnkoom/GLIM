#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H768 12L 50M-short feasibility smoke on 3060 8GB. Random data, 8 steps.
Measures VRAM peak + it/s only. Not an experiment plate. No cache touched."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113

CHARS = Path(r"G:\내 드라이브\GLIM116\glim_116_chars.json")
SEQ = 256
BATCH = 24
STEPS = 8
HIDDEN = 768
EXTRA = 6  # 6 base + 6 = 12 layers
HEADS = 8


def main() -> None:
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    chars = json.loads(CHARS.read_text(encoding="utf-8"))
    g61.HIDDEN = HIDDEN
    g62.HIDDEN = HIDDEN  # g62 copies HIDDEN at import; must rebind for 처방사영
    g61.LABEL_SMOOTH = 0.0
    g61.DROPOUT = 0.1
    g61.SEQ_LEN = SEQ
    g61.TAU_MAX = float(SEQ)
    g62.SEQ_LEN = SEQ
    g62.USE_BF16 = True
    g113.SEQ = SEQ

    table = g62.구조표만들기(chars, "bits58")
    model = g113.MixerXLSTM(table, SEQ, HEADS, EXTRA, 4).to(device)
    n = g113._개수(model)
    print(f"[모델] H{HIDDEN} 12L heads{HEADS} ff4  params {n:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, betas=(0.9, 0.95))
    torch.cuda.reset_peak_memory_stats()
    x = torch.randint(0, len(chars), (BATCH, SEQ), device=device)
    y = torch.randint(0, len(chars), (BATCH, SEQ), device=device)
    t0 = time.time()
    for step in range(STEPS):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024**3
        print(f"  step {step + 1}  loss {loss.item():.3f}  peak {peak:.2f} GiB")
    dt = (time.time() - t0) / STEPS
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"[결과] peak {peak:.2f} / {total:.2f} GiB  {1 / dt:.2f} it/s  "
          f"8138스텝 예상 {8138 * dt / 60:.0f}분")


if __name__ == "__main__":
    main()
