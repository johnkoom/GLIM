#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Same-prompt generation compare: GLIM60 language path vs live 116 app."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import torch

import GLIM_60_COLAB as g60

CKPT60 = Path("glim_60_role_lane_only.pt")
URL116 = "http://127.0.0.1:8768/api/generate"
OUT = Path("glim_60_vs_116_gen_compare.json")
PROMPTS = (
    "옛날 어느 작은 마을에",
    "오늘 연구실에서 우리는",
    "어제 시장에서",
)
RECIPES = (
    {"id": "app60", "temperature": 0.75, "top_k": 32, "seed": 21000, "max_new": 160},
    {"id": "app116", "temperature": 0.8, "top_k": 40, "seed": 1160, "max_new": 160},
)


def repeat4(text: str) -> float:
    grams = [text[i : i + 4] for i in range(max(0, len(text) - 3))]
    return 1.0 - len(set(grams)) / max(1, len(grams))


def unique_ratio(text: str) -> float:
    return len(set(text)) / max(1, len(text))


def gen116(**kw) -> dict:
    body = json.dumps(kw, ensure_ascii=False).encode()
    req = urllib.request.Request(
        URL116, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    text = d["continuation"]
    return {
        "continuation": text,
        "repeat4": float(d.get("repeat4", repeat4(text))),
        "unique": unique_ratio(text),
        "elapsed": float(d.get("elapsed_seconds", 0)),
    }


def load60():
    pack = torch.load(CKPT60, map_location="cpu", weights_only=False)
    state = pack["model_state"]
    model = g60.GLIM60LanguageModel(state["glim_emb.struct_table"])
    model.load_state_dict(state, strict=True)
    ceiling = float(pack.get("metadata", {}).get("decay_ceiling_w", 3.0))
    for block in model.blocks:
        block.tm.decay_w_max = ceiling
    model.float().eval()
    chars = list(pack["vocab_chars"])
    return model, chars


@torch.inference_mode()
def prefix_top(model, chars, prompt: str, k: int = 8) -> list[dict]:
    device = next(model.parameters()).device
    cid = {c: i for i, c in enumerate(chars, start=1)}
    ids = [cid.get(ch, g60.UNK_ID) for ch in prompt] or [cid.get(" ", g60.UNK_ID)]
    states = None
    logits = None
    for tok in ids:
        x = torch.tensor([[tok]], dtype=torch.long, device=device)
        logits, states = g60.언어_한걸음(model, x, states)
    prob = torch.softmax(logits[0].float(), dim=-1)
    top = torch.topk(prob, k)
    id_to = {i: c for i, c in enumerate(chars, start=1)}
    rows = []
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        ch = id_to.get(int(i), "□")
        rows.append({"ch": ch.replace("\n", "\\n").replace(" ", "␣"), "p": float(p)})
    return rows


def main() -> None:
    print("[60] load CPU", CKPT60)
    model, chars = load60()
    device = torch.device("cpu")
    rows = []
    for prompt in PROMPTS:
        tops = prefix_top(model, chars, prompt)
        print(f"[60 prefix] «{prompt}» {tops[:5]}")
        for rec in RECIPES:
            print(f"[60 gen] {rec['id']} «{prompt}»")
            text = g60.문장생성(
                model,
                prompt,
                chars,
                rec["max_new"],
                rec["temperature"],
                rec["top_k"],
                rec["seed"],
                device,
            )
            print(f"  60 {text[:80].replace(chr(10), ' ')}")
            print(f"[116 gen] {rec['id']} «{prompt}»")
            d116 = gen116(
                prompt=prompt,
                mode="sample",
                temperature=rec["temperature"],
                top_k=rec["top_k"],
                seed=rec["seed"],
                max_new=rec["max_new"],
                repeat_penalty=1.0,
            )
            print(f"  116 {d116['continuation'][:80].replace(chr(10), ' ')}")
            rows.append(
                {
                    "prompt": prompt,
                    "recipe": rec["id"],
                    "spec": rec,
                    "glim60_prefix_top": tops,
                    "glim60": {
                        "continuation": text,
                        "repeat4": repeat4(text),
                        "unique": unique_ratio(text),
                    },
                    "glim116": d116,
                }
            )
    payload = {
        "claim_boundary": "decode compare only. not 1.5. not a new train plate.",
        "note": "same T/k/seed/len; RNGs differ so strings are not paired samples.",
        "rows": rows,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[save]", OUT)


if __name__ == "__main__":
    main()
