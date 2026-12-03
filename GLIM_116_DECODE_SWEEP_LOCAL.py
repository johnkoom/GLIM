#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""116 ckpt 디코드 스윕. 학습 없음. 2G 아님. 1.5 아님."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113
import GLIM_116_XLSTM_2G_LOOK_COLAB as g116

기본ckpt = Path(r"G:\내 드라이브\GLIM116\glim_116_xlstm_2g.pt")
결과경로 = Path("glim_116_decode_sweep_results.json")
생성글자 = 120
시드 = 1160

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
    {"id": "greedy_pen115", "greedy": True, "temperature": 1.0, "top_k": 0,
     "repeat_penalty": 1.15, "no_repeat": 0},
    {"id": "greedy_pen130", "greedy": True, "temperature": 1.0, "top_k": 0,
     "repeat_penalty": 1.30, "no_repeat": 0},
    {"id": "greedy_norep4", "greedy": True, "temperature": 1.0, "top_k": 0,
     "repeat_penalty": 1.0, "no_repeat": 4},
    {"id": "sample_t08_k40", "greedy": False, "temperature": 0.8, "top_k": 40,
     "repeat_penalty": 1.0, "no_repeat": 0},
    {"id": "sample_t08_k40_pen115", "greedy": False, "temperature": 0.8, "top_k": 40,
     "repeat_penalty": 1.15, "no_repeat": 0},
    {"id": "sample_t10_k40", "greedy": False, "temperature": 1.0, "top_k": 40,
     "repeat_penalty": 1.0, "no_repeat": 0},
    {"id": "sample_t08_k80", "greedy": False, "temperature": 0.8, "top_k": 80,
     "repeat_penalty": 1.0, "no_repeat": 0},
    {"id": "sample_t07_k20", "greedy": False, "temperature": 0.7, "top_k": 20,
     "repeat_penalty": 1.0, "no_repeat": 0},
    {"id": "sample_t08_k40_norep4", "greedy": False, "temperature": 0.8, "top_k": 40,
     "repeat_penalty": 1.0, "no_repeat": 4},
)


def repeat_ngram_ratio(text: str, n: int) -> float:
    grams = [text[i:i + n] for i in range(max(0, len(text) - n + 1))]
    return 1.0 - len(set(grams)) / max(1, len(grams))


def distinct_n(text: str, n: int) -> float:
    grams = [text[i:i + n] for i in range(max(0, len(text) - n + 1))]
    return len(set(grams)) / max(1, len(grams))


def 연속루프(text: str) -> bool:
    if len(text) < 12:
        return False
    for n in (2, 3, 4, 5, 6, 8):
        unit = text[-n:]
        if len(set(unit)) == 1 and n <= 2:
            continue
        if text.endswith(unit * 3):
            return True
        count = 0
        i = 0
        while i + n <= len(text):
            if text[i:i + n] == unit:
                count += 1
                i += n
            else:
                count = 0
                i += 1
            if count >= 4:
                return True
    return False


def 점수(text: str) -> dict[str, Any]:
    tri = [text[i:i + 3] for i in range(max(0, len(text) - 2))]
    return {
        "trigram_repetition": 1.0 - len(set(tri)) / max(1, len(tri)),
        "repeat4": repeat_ngram_ratio(text, 4),
        "unique_ratio": len(set(text)) / max(1, len(text)),
        "distinct2": distinct_n(text, 2),
        "loop": 연속루프(text),
        "chars": len(text),
    }


def _패널티(logits: torch.Tensor, ids: list[int], penalty: float) -> torch.Tensor:
    if penalty <= 1.0 or not ids:
        return logits
    recent = torch.tensor(sorted(set(ids[-128:])), dtype=torch.long, device=logits.device)
    values = logits[recent]
    logits = logits.clone()
    logits[recent] = torch.where(values >= 0, values / penalty, values * penalty)
    return logits


def _금지금그램(logits: torch.Tensor, ids: list[int], n: int) -> torch.Tensor:
    if n <= 1 or len(ids) < n - 1:
        return logits
    seen: set[tuple[int, ...]] = set()
    for i in range(len(ids) - n + 1):
        seen.add(tuple(ids[i:i + n]))
    prefix = tuple(ids[-(n - 1):])
    banned = [tok for tok in range(logits.numel()) if prefix + (tok,) in seen]
    if not banned:
        return logits
    logits = logits.clone()
    logits[torch.tensor(banned, device=logits.device)] = float("-inf")
    return logits


@torch.inference_mode()
def 한줄(
    model: torch.nn.Module,
    chars: list[str],
    char_to_id: dict[str, int],
    device: torch.device,
    prompt: str,
    spec: dict[str, Any],
    seq: int,
) -> dict[str, Any]:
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
        logits = _패널티(logits, ids, float(spec["repeat_penalty"]))
        logits = _금지금그램(logits, ids, int(spec["no_repeat"]))
        if spec["greedy"]:
            if not torch.isfinite(logits).any():
                nxt = 0
            else:
                nxt = int(logits.argmax().item())
        else:
            logits = logits / max(float(spec["temperature"]), 1e-5)
            k = int(spec["top_k"])
            if k > 0 and k < logits.numel():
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
    row = 점수(text)
    row["prompt"] = prompt
    row["generated"] = text
    return row


def 요약(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(key: str) -> float:
        return float(np.mean([r[key] for r in rows]))

    return {
        "mean_repeat4": mean("repeat4"),
        "mean_trigram_repetition": mean("trigram_repetition"),
        "mean_unique_ratio": mean("unique_ratio"),
        "mean_distinct2": mean("distinct2"),
        "loop_rate": float(np.mean([1.0 if r["loop"] else 0.0 for r in rows])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(기본ckpt))
    ap.add_argument("--out", default=str(결과경로))
    args = ap.parse_args()
    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[ckpt] {ckpt}")

    pack = torch.load(ckpt, map_location="cpu", weights_only=False)
    chars = list(pack["chars"])
    seq = int(pack["seq"])
    step = int(pack["step"])
    state = pack["model"]
    del pack
    g62.USE_BF16 = True
    g116._seq고정(seq)
    table = g62.구조표만들기(chars, "bits58")
    model = g113.MixerXLSTM(table, seq, g116.XLSTM_HEADS, g116.XLSTM_EXTRA, g116.XLSTM_FF)
    model.load_state_dict(state, strict=True)
    del state, table
    gc.collect()
    model.to(device).eval()
    char_to_id = {c: i for i, c in enumerate(chars)}
    print(f"[모델] step {step}  seq {seq}  vocab {len(chars):,}  params {g113._개수(model):,}")

    t0 = time.time()
    recipes: dict[str, Any] = {}
    for spec in 레시피:
        print(f"\n[레시피] {spec['id']}")
        rows = []
        for prompt in 프롬프트:
            row = 한줄(model, chars, char_to_id, device, prompt, spec, seq)
            rows.append(row)
            flag = "LOOP" if row["loop"] else "ok"
            print(
                f"  {flag} r4={row['repeat4']:.3f}  «{prompt}» "
                f"{row['generated'][:48].replace(chr(10), ' ')}"
            )
        recipes[spec["id"]] = {"spec": spec, "summary": 요약(rows), "rows": rows}
        s = recipes[spec["id"]]["summary"]
        print(
            f"  평균 repeat4 {s['mean_repeat4']:.3f}  "
            f"tri {s['mean_trigram_repetition']:.3f}  "
            f"loop {s['loop_rate']:.2f}"
        )

    ranked = sorted(
        ((k, v["summary"]["mean_repeat4"], v["summary"]["loop_rate"])
         for k, v in recipes.items()),
        key=lambda x: (x[1], x[2]),
    )
    payload = {
        "experiment": "GLIM116_DECODE_SWEEP",
        "checkpoint": str(ckpt),
        "step": step,
        "seq": seq,
        "gen_chars": 생성글자,
        "prompts": list(프롬프트),
        "seconds": time.time() - t0,
        "ranked_by_repeat4": [
            {"id": k, "mean_repeat4": r4, "loop_rate": lp} for k, r4, lp in ranked
        ],
        "recipes": recipes,
        "claim_boundary": "decode-only on frozen 116 ckpt. not 2G train, not 1.5.",
    }
    out = Path(args.out)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[순위 repeat4 낮은 순]")
    for k, r4, lp in ranked:
        print(f"  {k:24}  r4 {r4:.3f}  loop {lp:.2f}")
    print(f"[저장] {out}")


if __name__ == "__main__":
    main()
