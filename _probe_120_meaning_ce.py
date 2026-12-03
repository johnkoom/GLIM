#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Frozen 120 vs locked 116/60 teacher-forced meaning CE. No train. Not 1.5."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113
import GLIM_116_XLSTM_2G_LOOK_COLAB as g116
import GLIM_120_XLSTM_2G_12L_LOOK_COLAB as g120

CKPT116 = Path(r"G:\내 드라이브\GLIM116\glim_116_xlstm_2g.pt")
CKPT120 = Path(r"G:\내 드라이브\GLIM120\glim_120_xlstm_2g_12l.pt")
OLD = Path("glim_60_vs_116_meaning_ce.json")
OUT = Path("glim_120_meaning_ce.json")

TEXTS = {
    "coherent_market": "어제 시장에서 사과를 사서 저녁에 가족과 나눠 먹었다.",
    "echo_price": "어제 시장에서 가격이 높은 가격의 가격을 가격으로 매입했다.",
    "contradict_weather": "서울의 날씨는 기온이 낮아 기온이 높아지고 있다.",
    "coherent_weather": "서울의 날씨는 아침부터 흐리고 기온이 낮아지고 있다.",
    "empty_grammar": "그러나 그것은 그것이 아니라 것이다.",
    "coref_ok": "철수는 책을 읽고 있었다. 그는 창가에 앉아 있었다.",
    "coref_break": "철수는 책을 읽고 있었다. 가격은 창가에 앉아 있었다.",
    "village_60": "옛날 어느 작은 마을에 놀러가서 부자가 되어 버린 장님이 있었다고 합니다.",
    "village_116_ok": "옛날 어느 작은 마을에서 만났습니다. 그러나 아버지는 가난하면서도 아버지의 가난한 마음을 알아차리고 그에게 다가갔습니다.",
    "village_116_loop": "옛날 어느 작은 마을에 다시 들어가서 다시 내려갔습니다. 한때 마을에 들어온 마을에 사는 마을에는 마을 사람들이 몰려들어",
}

PREFIXES = {
    "after_low_temp": "서울의 날씨는 기온이 낮아",
    "after_cheolsu": "철수는 책을 읽고 있었다. 그는",
    "after_price": "어제 시장에서 가격이",
    "after_village_e": "옛날 어느 작은 마을에",
}


def encode(chars: list[str], text: str) -> list[int]:
    cid = {c: i for i, c in enumerate(chars)}
    return [cid.get(ch, 0) for ch in text]


@torch.inference_mode()
def ce_ids(model, ids: list[int], device) -> float:
    if len(ids) < 2:
        return float("nan")
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor(ids[1:], dtype=torch.long, device=device)
    logits = model(x)[0].float()
    n = min(logits.size(0), y.size(0))
    return float(F.cross_entropy(logits[:n], y[:n], reduction="mean").item())


@torch.inference_mode()
def top_after(model, ids: list[int], id_to_ch, device, k: int = 8) -> list[dict]:
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(x)[0, -1].float()
    prob = torch.softmax(logits, dim=0)
    top = torch.topk(prob, k)
    rows = []
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        ch = id_to_ch.get(int(i), "□")
        rows.append({"ch": str(ch).replace("\n", "\\n").replace(" ", "␣"), "p": float(p)})
    return rows


def load_xlstm(ckpt: Path, extra: int, seq_fix, device: torch.device):
    pack = torch.load(ckpt, map_location="cpu", weights_only=False)
    chars = list(pack["chars"])
    seq = int(pack["seq"])
    step = int(pack["step"])
    state = pack["model"]
    del pack
    g62.USE_BF16 = device.type == "cuda"
    g61.DROPOUT = 0.1
    seq_fix(seq)
    table = g62.구조표만들기(chars, "bits58")
    model = g113.MixerXLSTM(table, seq, 8, extra, 4)
    model.load_state_dict(state, strict=True)
    del state, table
    model.to(device).eval()
    return model, chars, step, seq


def score_model(tag: str, model, chars, device) -> tuple[dict, dict]:
    to = {i: ch for i, ch in enumerate(chars)}
    texts = {}
    for name, text in TEXTS.items():
        ce = ce_ids(model, encode(chars, text), device)
        texts[name] = {"ce": ce, "bpc": ce / math.log(2), "text": text}
        print(f"  {tag:4} {name:20}  CE {ce:.4f}  BPC {ce / math.log(2):.4f}")
    prefs = {}
    for name, pref in PREFIXES.items():
        prefs[name] = top_after(model, encode(chars, pref), to, device)
        top3 = " ".join(
            f"{r['ch'].replace('␣', '_')} {r['p']:.3f}" for r in prefs[name][:3]
        )
        print(f"  {tag:4} [{name}] {top3}")
    return texts, prefs


def gaps(texts: dict, key: str) -> dict[str, float]:
    event = texts["coherent_market"][key]
    echo = texts["echo_price"][key]
    ok = texts["coref_ok"][key]
    br = texts["coref_break"][key]
    empty = texts["empty_grammar"][key]
    return {
        "echo_minus_event": echo - event,
        "event_minus_echo": event - echo,
        "coref_penalty": br - ok,
        "empty_minus_event": empty - event,
    }


def main() -> None:
    t0 = time.time()
    old = json.loads(OLD.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    print("[claim] frozen probe. not train. not 1.5. 116 exam sentences.")

    print("[116]")
    m116, c116, step116, seq116 = load_xlstm(CKPT116, g116.XLSTM_EXTRA, g116._seq고정, device)
    t116, p116 = score_model("116", m116, c116, device)
    del m116
    if device.type == "cuda":
        torch.cuda.empty_cache()

    locked = old["texts"]["coherent_market"]["ce116"]
    now = t116["coherent_market"]["ce"]
    print(f"[check] 116 coherent_market locked {locked:.4f} now {now:.4f}  Δ {now - locked:+.4f}")
    if abs(now - locked) > 0.02:
        raise RuntimeError("116 CE 재현 실패. 120 숫자를 믿지 마.")

    print("[120]")
    extra = g120.XLSTM_EXTRA
    if extra != 6:
        raise RuntimeError(f"120 extra={extra} 이라 12층이 아니다")
    m120, c120, step120, seq120 = load_xlstm(CKPT120, extra, g120._seq고정, device)
    t120, p120 = score_model("120", m120, c120, device)
    del m120
    if device.type == "cuda":
        torch.cuda.empty_cache()

    g116v = {k: v["ce"] for k, v in t116.items()}
    g120v = {k: v["ce"] for k, v in t120.items()}
    g60v = {k: old["texts"][k]["ce60"] for k in TEXTS}
    payload = {
        "experiment": "GLIM120_MEANING_CE_PROBE",
        "claim_boundary": "frozen 120 vs locked 116/60 teacher-forced CE. not train, not 1.5, not slope.",
        "device": str(device),
        "ckpt116": str(CKPT116),
        "ckpt120": str(CKPT120),
        "step116": step116,
        "step120": step120,
        "seq116": seq116,
        "seq120": seq120,
        "texts": {
            name: {
                "text": text,
                "ce60": g60v[name],
                "ce116": g116v[name],
                "ce120": g120v[name],
                "bpc60": g60v[name] / math.log(2),
                "bpc116": g116v[name] / math.log(2),
                "bpc120": g120v[name] / math.log(2),
            }
            for name, text in TEXTS.items()
        },
        "gaps": {
            "60": gaps({k: {"ce": g60v[k]} for k in TEXTS}, "ce"),
            "116": gaps(t116, "ce"),
            "120": gaps(t120, "ce"),
        },
        "prefixes": {
            name: {
                "glim60": old["prefixes"][name]["glim60"],
                "glim116": p116[name],
                "glim120": p120[name],
            }
            for name in PREFIXES
        },
        "seconds": time.time() - t0,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gaps] event-echo  60", payload["gaps"]["60"]["event_minus_echo"],
          "116", payload["gaps"]["116"]["event_minus_echo"],
          "120", payload["gaps"]["120"]["event_minus_echo"])
    print("[gaps] coref      60", payload["gaps"]["60"]["coref_penalty"],
          "116", payload["gaps"]["116"]["coref_penalty"],
          "120", payload["gaps"]["120"]["coref_penalty"])
    print("[save]", OUT, f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        raise
    sys.exit(0)
