#!/usr/bin/env python3
"""GLIM 103 — GPU 없이 58비트 코드북 계측.

62 본런과 파일·CUDA를 공유하지 않는다. torch 금지.
11,172 음절 닫힌 집합에서:
  - 비트 occupancy / 엔트로피 / 선형 랭크
  - 언어 클래스 vs 단일 비트 junta (Inf_i, MI, 1비트 분류)
  - 코드북 Hamming-1 이웃 (뒤집어서 유효 음절인가)
  - 가획·모음방향 쌍의 해밍
  - 자소 공유 vs 해밍 (전쌍 상관)
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path("glim_103_bit_influence.json")

CHOSUNG = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
JUNGSUNG = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
JONGSUNG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ",
            "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ",
            "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]

CONSONANT_BITS = {
    "ㄱ": "1011", "ㄲ": "10111011", "ㄴ": "1110", "ㄷ": "101110",
    "ㄸ": "101110101110", "ㄹ": "1011101110", "ㅁ": "11101110",
    "ㅂ": "11111010", "ㅃ": "1111101011111010", "ㅅ": "1111",
    "ㅆ": "11111111", "ㅇ": "0", "ㅈ": "101111", "ㅉ": "101111101111",
    "ㅊ": "11101111", "ㅋ": "101011", "ㅌ": "10111010", "ㅍ": "10111110",
    "ㅎ": "11100",
}
VOWEL_BITS = {
    "ㅏ": "1111", "ㅐ": "111111", "ㅑ": "11111111", "ㅒ": "1111111111",
    "ㅓ": "1110", "ㅔ": "111011", "ㅕ": "11101110", "ㅖ": "1110111011",
    "ㅗ": "1000", "ㅘ": "10001111", "ㅙ": "1000111111", "ㅚ": "100011",
    "ㅛ": "10001000", "ㅜ": "1001", "ㅝ": "10011110", "ㅞ": "1001111011",
    "ㅟ": "100111", "ㅠ": "10011001", "ㅡ": "10", "ㅢ": "1011", "ㅣ": "11",
}
for k, (a, b) in {
    "ㄳ": ("ㄱ", "ㅅ"), "ㄵ": ("ㄴ", "ㅈ"), "ㄶ": ("ㄴ", "ㅎ"),
    "ㄺ": ("ㄹ", "ㄱ"), "ㄻ": ("ㄹ", "ㅁ"), "ㄼ": ("ㄹ", "ㅂ"),
    "ㄽ": ("ㄹ", "ㅅ"), "ㄾ": ("ㄹ", "ㅌ"), "ㄿ": ("ㄹ", "ㅍ"),
    "ㅀ": ("ㄹ", "ㅎ"), "ㅄ": ("ㅂ", "ㅅ"),
}.items():
    CONSONANT_BITS[k] = CONSONANT_BITS[a] + CONSONANT_BITS[b]

CHO_LEN_B, CHO_SLOT = 5, 16
JUNG_LEN_B, JUNG_SLOT = 4, 10
JONG_LEN_B, JONG_SLOT = 5, 18
DIM = 58
ZONES = {
    "cho_len": (0, 5),
    "cho_slot": (5, 21),
    "jung_len": (21, 25),
    "jung_slot": (25, 35),
    "jong_len": (35, 40),
    "jong_slot": (40, 58),
}

BRIGHT = set("ㅏㅑㅗㅛㅘㅐㅒㅙ")
DARK = set("ㅓㅕㅜㅠㅝㅔㅖㅞ")
NEUTRAL = set("ㅣㅡㅢㅚㅟ")
TENSE = set("ㄲㄸㅃㅆㅉ")
ASPIRATED = set("ㅋㅌㅍㅊㅎ")
COMPOUND_JONG = {"ㄳ", "ㄵ", "ㄶ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅄ"}

STROKE_PAIRS = [
    ("ㄱ", "ㅋ"), ("ㄴ", "ㄷ"), ("ㄷ", "ㅌ"),
    ("ㅅ", "ㅈ"), ("ㅈ", "ㅊ"), ("ㅁ", "ㅂ"), ("ㅂ", "ㅍ"),
]
VOWEL_DIR_PAIRS = [
    ("ㅏ", "ㅓ"), ("ㅗ", "ㅜ"), ("ㅑ", "ㅕ"), ("ㅛ", "ㅠ"),
    ("ㅐ", "ㅔ"), ("ㅘ", "ㅝ"),
]


def bits58(ci: int, ji: int, ti: int) -> str:
    cb = CONSONANT_BITS[CHOSUNG[ci]]
    jb = VOWEL_BITS[JUNGSUNG[ji]]
    tb = CONSONANT_BITS[JONGSUNG[ti]] if JONGSUNG[ti] else ""
    return (
        format(len(cb), "05b") + cb.ljust(CHO_SLOT, "0")
        + format(len(jb), "04b") + jb.ljust(JUNG_SLOT, "0")
        + format(len(tb), "05b") + tb.ljust(JONG_SLOT, "0")
    )


def entropy_bern(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)))


def mi_bit_label(bit: np.ndarray, y: np.ndarray) -> float:
    n = len(y)
    hy = entropy_bern(float(y.mean()))
    acc = 0.0
    for b in (0, 1):
        m = bit == b
        c = int(m.sum())
        if c == 0:
            continue
        acc += (c / n) * entropy_bern(float(y[m].mean()))
    return hy - acc


def best_stump(bit: np.ndarray, y: np.ndarray) -> dict:
    acc1 = float((bit == y).mean())
    acc0 = float((bit != y).mean())
    if acc1 >= acc0:
        return {"acc": acc1, "polarity": "bit==label"}
    return {"acc": acc0, "polarity": "bit!=label"}


def bin_int(row: np.ndarray) -> int:
    v = 0
    for b in row:
        v = (v << 1) | int(b)
    return v


def main() -> None:
    n = 19 * 21 * 28
    codes = []
    meta = []
    for ci in range(19):
        for ji in range(21):
            for ti in range(28):
                s = bits58(ci, ji, ti)
                codes.append(s)
                meta.append((ci, ji, ti))
    X = np.array([[int(c) for c in s] for s in codes], dtype=np.uint8)
    assert X.shape == (n, DIM)
    assert len(set(codes)) == n

    code_to_idx = {s: i for i, s in enumerate(codes)}

    occ = X.mean(axis=0)
    bit_rows = []
    for i in range(DIM):
        zone = next(z for z, (a, b) in ZONES.items() if a <= i < b)
        bit_rows.append({
            "i": i,
            "zone": zone,
            "p1": float(occ[i]),
            "entropy": entropy_bern(float(occ[i])),
            "constant": bool(occ[i] in (0.0, 1.0)),
        })

    Xf = X.astype(np.float64)
    rank = int(np.linalg.matrix_rank(Xf, tol=1e-8))
    svals = np.linalg.svd(Xf, compute_uv=False)
    svals = svals / svals[0]
    eff_rank = float((svals ** 2).sum() ** 2 / (svals ** 4).sum())

    ci = np.array([m[0] for m in meta])
    ji = np.array([m[1] for m in meta])
    ti = np.array([m[2] for m in meta])
    cho = np.array([CHOSUNG[c] for c in ci])
    jung = np.array([JUNGSUNG[j] for j in ji])

    labels = {
        "has_jong": (ti != 0).astype(np.uint8),
        "bright_vowel": np.array([JUNGSUNG[j] in BRIGHT for j in ji], dtype=np.uint8),
        "dark_vowel": np.array([JUNGSUNG[j] in DARK for j in ji], dtype=np.uint8),
        "neutral_vowel": np.array([JUNGSUNG[j] in NEUTRAL for j in ji], dtype=np.uint8),
        "tense_cho": np.array([CHOSUNG[c] in TENSE for c in ci], dtype=np.uint8),
        "aspirated_cho": np.array([CHOSUNG[c] in ASPIRATED for c in ci], dtype=np.uint8),
        "ieung_cho": (cho == "ㅇ").astype(np.uint8),
        "jung_eu": (jung == "ㅡ").astype(np.uint8),
        "jung_i": (jung == "ㅣ").astype(np.uint8),
        "compound_jong": np.array(
            [JONGSUNG[t] in COMPOUND_JONG for t in ti], dtype=np.uint8
        ),
    }

    # 설계상 길이 prefix → 정수. 가역이면 acc=1.
    cho_len_true = np.array([len(CONSONANT_BITS[CHOSUNG[c]]) for c in ci])
    jung_len_true = np.array([len(VOWEL_BITS[JUNGSUNG[j]]) for j in ji])
    jong_len_true = np.array(
        [len(CONSONANT_BITS[JONGSUNG[t]]) if JONGSUNG[t] else 0 for t in ti]
    )
    cho_len_dec = np.array([bin_int(r) for r in X[:, 0:5]])
    jung_len_dec = np.array([bin_int(r) for r in X[:, 21:25]])
    jong_len_dec = np.array([bin_int(r) for r in X[:, 35:40]])
    designed = {
        "cho_len_prefix_exact": float((cho_len_dec == cho_len_true).mean()),
        "jung_len_prefix_exact": float((jung_len_dec == jung_len_true).mean()),
        "jong_len_prefix_exact": float((jong_len_dec == jong_len_true).mean()),
        "has_jong_from_jong_len_nonzero": float(
            ((jong_len_dec != 0) == (ti != 0)).mean()
        ),
        "ieung_from_cho_slot0_zero": float(
            ((X[:, 5] == 0) == (cho == "ㅇ")).mean()
        ),
    }

    class_report = {}
    for name, y in labels.items():
        majority = float(max(y.mean(), 1.0 - y.mean()))
        stumps = []
        for i in range(DIM):
            if bit_rows[i]["constant"]:
                continue
            st = best_stump(X[:, i], y)
            stumps.append({
                "i": i,
                "zone": bit_rows[i]["zone"],
                "acc": st["acc"],
                "lift_vs_majority": st["acc"] - majority,
                "polarity": st["polarity"],
                "mi": mi_bit_label(X[:, i], y),
            })
        stumps.sort(key=lambda r: -r["mi"])
        top = stumps[0]
        class_report[name] = {
            "prevalence": float(y.mean()),
            "majority_acc": majority,
            "best_bit_by_mi": top,
            "top5_by_mi": stumps[:5],
            "junta": top["acc"] >= 0.999 and top["mi"] > 0.01,
            "near_junta": top["acc"] >= 0.95 and top["lift_vs_majority"] >= 0.05,
        }

    # codebook Hamming-1: flip bit i, still a syllable?
    valid_deg = np.zeros(DIM, dtype=np.int64)
    g_change = {k: np.zeros(DIM, dtype=np.int64) for k in labels}
    for idx, s in enumerate(codes):
        b = list(s)
        for i in range(DIM):
            b[i] = "1" if b[i] == "0" else "0"
            t = "".join(b)
            b[i] = s[i]
            j = code_to_idx.get(t)
            if j is None:
                continue
            valid_deg[i] += 1
            for k, y in labels.items():
                if y[idx] != y[j]:
                    g_change[k][i] += 1

    h1 = []
    for i in range(DIM):
        row = {
            "i": i,
            "zone": bit_rows[i]["zone"],
            "valid_neighbors": int(valid_deg[i]),
            "p_valid": float(valid_deg[i] / n),
        }
        for k in labels:
            den = int(valid_deg[i])
            row[f"p_change_{k}"] = (
                float(g_change[k][i] / den) if den else None
            )
        h1.append(row)

    # 가획 쌍: 같은 중·종, 초성만 가획
    stroke_hamming = []
    for a, b in STROKE_PAIRS:
        ia, ib = CHOSUNG.index(a), CHOSUNG.index(b)
        d = []
        for ji_ in range(21):
            for ti_ in range(28):
                xa = np.fromiter(bits58(ia, ji_, ti_), dtype=np.uint8)
                xb = np.fromiter(bits58(ib, ji_, ti_), dtype=np.uint8)
                d.append(int((xa != xb).sum()))
        stroke_hamming.append({
            "pair": f"{a}->{b}",
            "mean_hamming": float(np.mean(d)),
            "min": int(np.min(d)),
            "max": int(np.max(d)),
            "len_grew": len(CONSONANT_BITS[b]) > len(CONSONANT_BITS[a]),
            "base_bits": CONSONANT_BITS[a],
            "derived_bits": CONSONANT_BITS[b],
        })

    vowel_hamming = []
    for a, b in VOWEL_DIR_PAIRS:
        ia, ib = JUNGSUNG.index(a), JUNGSUNG.index(b)
        d = []
        for ci_ in range(19):
            for ti_ in range(28):
                xa = np.fromiter(bits58(ci_, ia, ti_), dtype=np.uint8)
                xb = np.fromiter(bits58(ci_, ib, ti_), dtype=np.uint8)
                d.append(int((xa != xb).sum()))
        vowel_hamming.append({
            "pair": f"{a}<->{b}",
            "mean_hamming": float(np.mean(d)),
            "min": int(np.min(d)),
            "max": int(np.max(d)),
            "a_bits": VOWEL_BITS[a],
            "b_bits": VOWEL_BITS[b],
        })

    # 자소 공유 vs 해밍: 2M 랜덤 쌍 + 전 음절 vs 초성만 다른 슬라이스
    rng = np.random.default_rng(103)
    m = 400_000
    i1 = rng.integers(0, n, size=m)
    i2 = rng.integers(0, n, size=m)
    mask = i1 != i2
    i1, i2 = i1[mask], i2[mask]
    ham = (X[i1] != X[i2]).sum(axis=1).astype(np.float64)
    share = (
        (ci[i1] == ci[i2]).astype(np.float64)
        + (ji[i1] == ji[i2]).astype(np.float64)
        + (ti[i1] == ti[i2]).astype(np.float64)
    )
    # Pearson
    def corr(a, b) -> float:
        a = a - a.mean()
        b = b - b.mean()
        den = float(np.sqrt((a * a).sum() * (b * b).sum()))
        return float((a * b).sum() / den) if den else 0.0

    same_cho_only = []
    for ji_ in range(21):
        for ti_ in range(28):
            idxs = [ci_ * 21 * 28 + ji_ * 28 + ti_ for ci_ in range(19)]
            block = X[idxs]
            # mean pairwise hamming in this 19-set
            diffs = block[:, None, :] != block[None, :, :]
            tri = np.triu_indices(19, 1)
            same_cho_only.append(float(diffs[tri].sum(axis=1).mean()))

    payload = {
        "n_syllables": n,
        "unique_codes": n,
        "rank": rank,
        "eff_rank": eff_rank,
        "singular_values_rel": [float(x) for x in svals],
        "bits": bit_rows,
        "constant_bits": [r["i"] for r in bit_rows if r["constant"]],
        "designed_recovery": designed,
        "classes": class_report,
        "hamming1": h1,
        "stroke_addition": stroke_hamming,
        "vowel_direction_pairs": vowel_hamming,
        "geometry": {
            "random_pairs": int(len(ham)),
            "corr_hamming_jamo_share": corr(ham, share),
            "mean_hamming_random": float(ham.mean()),
            "mean_jamo_share_random": float(share.mean()),
            "mean_hamming_same_jung_jong_vary_cho": float(np.mean(same_cho_only)),
        },
        "note": "CPU only. No torch. Does not touch GLIM_61/62 or CUDA.",
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"rank {rank}  eff_rank {eff_rank:.2f}  const_bits {payload['constant_bits']}")
    print("--- designed recovery ---")
    for k, v in designed.items():
        print(f"  {k:40s} {v:.6f}")
    print("--- classes (best bit by MI, const bits excluded) ---")
    for name, r in class_report.items():
        b = r["best_bit_by_mi"]
        flag = "JUNTA" if r["junta"] else ("NEAR" if r["near_junta"] else "")
        print(f"  {name:16s} bit{b['i']:02d}({b['zone']:9s}) "
              f"acc={b['acc']:.4f} maj={r['majority_acc']:.4f} "
              f"lift={b['lift_vs_majority']:+.4f} MI={b['mi']:.4f} {flag}")
    alive = [r for r in h1 if r["p_valid"] > 0]
    print(f"--- Hamming-1 valid bits {len(alive)}/{DIM} ---")
    for r in alive:
        print(f"  bit{r['i']:02d}({r['zone']:9s}) p_valid={r['p_valid']:.3f}")
    print("--- 가획 해밍 ---")
    for r in stroke_hamming:
        print(f"  {r['pair']:6s}  mean {r['mean_hamming']:.2f}  "
              f"[{r['min']},{r['max']}]  grew={r['len_grew']}")
    print("--- 모음 방향 쌍 해밍 ---")
    for r in vowel_hamming:
        print(f"  {r['pair']:8s} mean {r['mean_hamming']:.2f}  [{r['min']},{r['max']}]")
    g = payload["geometry"]
    print(f"corr(hamming, jamo_share)={g['corr_hamming_jamo_share']:.4f}  "
          f"E[d_H]={g['mean_hamming_random']:.2f}")
    print(f"[저장] {OUT}")


if __name__ == "__main__":
    main()
