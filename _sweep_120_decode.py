#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""120 ckpt 디코드 스윕. 학습 없음. 출력기 손보기로 충분한지 판정용. 1.5 아님."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113
import GLIM_120_XLSTM_2G_12L_LOOK_COLAB as g120
import GLIM_116_DECODE_SWEEP_LOCAL as sw

CKPT = Path(r"G:\내 드라이브\GLIM120\glim_120_xlstm_2g_12l.pt")
OUT = Path("glim_120_decode_sweep_results.json")
생성글자 = 160
시드 = 21000

프롬프트 = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
    "한국의 수도는",
    "철수는 책을 읽고",
    "어제 시장에서",
    "서울의 날씨는",
)

레시피 = (
    {"id": "greedy", "greedy": True, "temperature": 1.0, "top_k": 0,
     "repeat_penalty": 1.0, "no_repeat": 0},
    {"id": "product_t075_k32", "greedy": False, "temperature": 0.75, "top_k": 32,
     "repeat_penalty": 1.0, "no_repeat": 0},
    {"id": "product_pen110", "greedy": False, "temperature": 0.75, "top_k": 32,
     "repeat_penalty": 1.10, "no_repeat": 0},
    {"id": "product_pen120", "greedy": False, "temperature": 0.75, "top_k": 32,
     "repeat_penalty": 1.20, "no_repeat": 0},
    {"id": "product_norep4", "greedy": False, "temperature": 0.75, "top_k": 32,
     "repeat_penalty": 1.0, "no_repeat": 4},
    {"id": "greedy_pen115", "greedy": True, "temperature": 1.0, "top_k": 0,
     "repeat_penalty": 1.15, "no_repeat": 0},
    {"id": "greedy_norep4", "greedy": True, "temperature": 1.0, "top_k": 0,
     "repeat_penalty": 1.0, "no_repeat": 4},
)


@torch.inference_mode()
def 한줄(model, chars, char_to_id, device, prompt, spec, seq) -> dict[str, Any]:
    ids = [char_to_id.get(ch, 0) for ch in prompt] or [0]
    amp = device.type == "cuda" and g62.USE_BF16
    prompt_seed = 시드 + 17 * (프롬프트.index(prompt) + 1)
    rs = np.random.RandomState(prompt_seed)
    if not spec["greedy"]:
        torch.manual_seed(prompt_seed)
    gen: list[int] = []
    for _ in range(생성글자):
        x = torch.tensor(ids[-seq:], dtype=torch.long, device=device).unsqueeze(0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(x)[0, -1].float()
        logits = sw._패널티(logits, ids, float(spec["repeat_penalty"]))
        logits = sw._금지금그램(logits, ids, int(spec["no_repeat"]))
        if spec["greedy"]:
            nxt = int(logits.argmax().item()) if torch.isfinite(logits).any() else 0
        else:
            logits = logits / max(float(spec["temperature"]), 1e-5)
            k = int(spec["top_k"])
            if 0 < k < logits.numel():
                v, i = torch.topk(logits, k)
                mask = torch.full_like(logits, float("-inf"))
                mask.scatter_(0, i, v)
                logits = mask
            if not torch.isfinite(logits).any():
                nxt = 0
            else:
                dist = torch.softmax(logits, dim=0).cpu().numpy()
                dist = np.clip(dist, 0, None)
                s = float(dist.sum())
                nxt = int(rs.choice(len(dist), p=dist / s)) if s > 0 else 0
        ids.append(nxt)
        gen.append(nxt)
    text = "".join(chars[i] if 0 <= i < len(chars) else "�" for i in gen)
    row = sw.점수(text)
    row["prompt"] = prompt
    row["generated"] = text
    return row


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device}")
    pack = torch.load(CKPT, map_location="cpu", weights_only=False)
    chars = list(pack["chars"])
    seq = int(pack["seq"])
    step = int(pack["step"])
    state = pack["model"]
    del pack
    g62.USE_BF16 = device.type == "cuda"
    g120._seq고정(seq)
    table = g62.구조표만들기(chars, "bits58")
    model = g113.MixerXLSTM(table, seq, g120.XLSTM_HEADS, g120.XLSTM_EXTRA, g120.XLSTM_FF)
    model.load_state_dict(state, strict=True)
    del state, table
    gc.collect()
    model.to(device).eval()
    char_to_id = {c: i for i, c in enumerate(chars)}
    print(f"[모델] 120 step {step} seq {seq} params {g113._개수(model):,}")

    t0 = time.time()
    recipes: dict[str, Any] = {}
    for spec in 레시피:
        print(f"\n[레시피] {spec['id']}")
        rows = []
        for prompt in 프롬프트:
            row = 한줄(model, chars, char_to_id, device, prompt, spec, seq)
            rows.append(row)
            flag = "LOOP" if row["loop"] else "ok"
            print(f"  {flag} r4={row['repeat4']:.3f}  «{prompt}» "
                  f"{row['generated'][:48].replace(chr(10), ' ')}")
        recipes[spec["id"]] = {"spec": spec, "summary": sw.요약(rows), "rows": rows}
        s = recipes[spec["id"]]["summary"]
        print(f"  평균 repeat4 {s['mean_repeat4']:.3f}  loop {s['loop_rate']:.2f}")

    ranked = sorted(
        ((k, v["summary"]["mean_repeat4"], v["summary"]["loop_rate"])
         for k, v in recipes.items()),
        key=lambda x: (x[1], x[2]),
    )
    OUT.write_text(json.dumps({
        "experiment": "GLIM120_DECODE_SWEEP",
        "checkpoint": str(CKPT),
        "step": step,
        "seq": seq,
        "gen_chars": 생성글자,
        "seconds": time.time() - t0,
        "ranked_by_repeat4": [
            {"id": k, "mean_repeat4": r4, "loop_rate": lp} for k, r4, lp in ranked
        ],
        "recipes": recipes,
        "claim_boundary": "decode-only on frozen 120 ckpt. no train. not 1.5.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[순위 repeat4 낮은 순]")
    for k, r4, lp in ranked:
        print(f"  {k:20}  r4 {r4:.3f}  loop {lp:.2f}")
    print(f"[저장] {OUT}")


if __name__ == "__main__":
    main()
