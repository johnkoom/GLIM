"""GLIM 원리 감사 — 1=ㅣ, 0=ㅇ 이 어디까지 살아있나.

학습 0. 인코더와 봉인 체크포인트가 이미 가진 값만 측정한다.

원리 (glim_encoder original 주석):
    X = "10"  수평 획 ㅡ
    Y = "11"  수직 획 ㅣ
    O = "0"   비어있음 ㅇ
    모음 = 기반축(X/Y) + 방향(상하좌우 2비트)
    자음 = 획의 나열 (가획 = 획 추가)

즉 원리의 주장은 세 가지다.
    P1. 획 수가 비트 길이로 보존된다        (가획 = 길이 증가)
    P2. 획 종류가 비트 패턴으로 구분된다     (ㅡ vs ㅣ)
    P3. 모음 방향이 2비트로 직교 인코딩된다  (상/하/좌/우)

이 셋이 58비트 프레임 → 학습 사영 → 은닉표현 을 지나며
어디까지 살아남는지를 단계별로 잰다.

단계:
    S0. 자모 수준 — 원리가 비트에 실제로 있는가
    S1. 58비트 프레임 — 슬롯화·길이prefix 후에도 남는가
    S2. 학습 사영 P(512x58) 통과 후 — 선형변환이 원리축을 유지/파괴하는가
    S3. 원리축 vs 임의축 — 원리가 특별한가, 아니면 아무 분할이나 같은가
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import numpy as np
import torch

import glim_encoder as E

BASE = Path(__file__).resolve().parent
CKPT = BASE / "glim_60_role_lane_only.pt"
OUT = BASE / "glim_principle_audit.json"


# ============================================================
# S0. 자모 수준 — 원리가 비트에 있는가
# ============================================================
def s0_jamo_level():
    res = {}

    # P1: 가획쌍에서 비트길이가 실제로 늘어나는가
    added_stroke_pairs = [
        ("ㄱ", "ㅋ"), ("ㄴ", "ㄷ"), ("ㄷ", "ㅌ"),
        ("ㅅ", "ㅈ"), ("ㅈ", "ㅊ"), ("ㅁ", "ㅂ"), ("ㅂ", "ㅍ"),
    ]
    p1 = []
    for base, derived in added_stroke_pairs:
        b, d = E.CONSONANT_BITS[base], E.CONSONANT_BITS[derived]
        p1.append({
            "pair": f"{base}->{derived}",
            "base_len": len(b), "derived_len": len(d),
            "grew": len(d) > len(b),
            "base_bits": b, "derived_bits": d,
        })
    res["P1_stroke_addition"] = {
        "pairs": p1,
        "grew_fraction": sum(x["grew"] for x in p1) / len(p1),
    }

    # P2: X(수평)와 Y(수직)가 구분 가능한가 — 자모별 X/Y 개수
    def count_xy(bits: str):
        x = y = 0
        i = 0
        while i < len(bits):
            if bits[i] == "0":
                i += 1
            else:
                pair = bits[i:i + 2]
                if pair == "10":
                    x += 1
                elif pair == "11":
                    y += 1
                i += 2
        return x, y

    xy = {j: count_xy(b) for j, b in E.CONSONANT_BITS.items()}
    # 서로 다른 자음이 같은 (x,y) 개수를 갖는 충돌
    inv: dict[tuple, list] = {}
    for j, c in xy.items():
        inv.setdefault(c, []).append(j)
    collisions = {str(k): v for k, v in inv.items() if len(v) > 1}
    res["P2_stroke_type"] = {
        "per_consonant_xy": {j: list(c) for j, c in xy.items()},
        "xy_count_collisions": collisions,
        "distinct_xy_profiles": len(inv),
        "consonants": len(xy),
    }

    # P3: 모음 방향 2비트가 직교하는가
    dirs = {"UP": E.DIR_UP, "DOWN": E.DIR_DOWN, "LEFT": E.DIR_LEFT, "RIGHT": E.DIR_RIGHT}
    res["P3_vowel_direction"] = {
        "codes": dirs,
        "note": "상/하=X축(10) 뒤, 좌/우=Y축(11) 뒤에 붙는다",
        "vowel_bits": dict(E.VOWEL_BITS),
    }
    return res


# ============================================================
# S1. 58비트 프레임에서 원리 회수 가능한가
# ============================================================
def s1_frame_level(table: np.ndarray, vocab: list[str]):
    """프레임에서 획 수(=payload 길이)를 선형으로 읽어낼 수 있는가."""
    L = E  # alias
    cho_len_bits = L.CHO_LEN_BITS
    jung_len_bits = L.JUNG_LEN_BITS
    jong_len_bits = L.JONG_LEN_BITS
    cho_slot = L.CHO_SLOT_BITS
    jung_slot = L.JUNG_SLOT_BITS

    o_cho_len = 0
    o_cho_slot = cho_len_bits
    o_jung_len = o_cho_slot + cho_slot
    o_jung_slot = o_jung_len + jung_len_bits
    o_jong_len = o_jung_slot + jung_slot
    o_jong_slot = o_jong_len + jong_len_bits

    zones = {
        "cho_len": (o_cho_len, o_cho_slot),
        "cho_slot": (o_cho_slot, o_jung_len),
        "jung_len": (o_jung_len, o_jung_slot),
        "jung_slot": (o_jung_slot, o_jong_len),
        "jong_len": (o_jong_len, o_jong_slot),
        "jong_slot": (o_jong_slot, 58),
    }

    hangul_rows, lengths = [], []
    for idx, ch in enumerate(vocab, start=1):
        if "가" <= ch <= "힣":
            bits = E.encode_syllable(ch)
            if bits is None:
                continue
            cho, jung, jong = E.decompose_syllable(ch)
            hangul_rows.append(idx)
            lengths.append({
                "cho": len(E.get_consonant_bits(cho)),
                "jung": len(E.get_vowel_bits(jung)),
                "jong": len(E.get_consonant_bits(jong)) if jong else 0,
            })
    rows = np.asarray(hangul_rows)
    X = table[rows]                                    # (N, 58)

    out = {"hangul_in_vocab": int(len(rows)), "zone_offsets": zones}
    for part in ("cho", "jung", "jong"):
        y = np.asarray([d[part] for d in lengths], dtype=np.float64)
        # 길이 prefix 구역만으로 복원되는가 (설계상 당연히 되어야 함)
        s, e = zones[f"{part}_len"]
        A = np.concatenate([X[:, s:e], np.ones((len(X), 1))], axis=1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        r2_prefix = 1.0 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
        # 슬롯 구역만으로 복원되는가 (패딩된 payload)
        s2, e2 = zones[f"{part}_slot"]
        A2 = np.concatenate([X[:, s2:e2], np.ones((len(X), 1))], axis=1)
        coef2, *_ = np.linalg.lstsq(A2, y, rcond=None)
        pred2 = A2 @ coef2
        r2_slot = 1.0 - ((y - pred2) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
        out[f"{part}_length_recovery"] = {
            "from_length_prefix_R2": float(r2_prefix),
            "from_slot_payload_R2": float(r2_slot),
            "mean_length": float(y.mean()),
        }
    return out, rows, lengths


# ============================================================
# S2/S3. 학습 사영 통과 후 원리축이 남는가
# ============================================================
def s2_projection(table, P, bias, ln_w, ln_b, rows, lengths):
    X = table[rows].astype(np.float64)
    H = X @ P.T.astype(np.float64) + bias.astype(np.float64)
    mu = H.mean(axis=1, keepdims=True)
    var = H.var(axis=1, keepdims=True)
    H = (H - mu) / np.sqrt(var + 1e-5) * ln_w.astype(np.float64) + ln_b.astype(np.float64)

    def linear_r2(target):
        A = np.concatenate([H, np.ones((len(H), 1))], axis=1)
        coef, *_ = np.linalg.lstsq(A, target, rcond=None)
        pred = A @ coef
        ss_res = ((target - pred) ** 2).sum()
        ss_tot = ((target - target.mean()) ** 2).sum()
        return float(1.0 - ss_res / max(ss_tot, 1e-12))

    res = {}
    for part in ("cho", "jung", "jong"):
        y = np.asarray([d[part] for d in lengths], dtype=np.float64)
        res[f"{part}_length_from_hidden_R2"] = linear_r2(y)

    # 총 획 수 (원리의 핵심량)
    total = np.asarray([d["cho"] + d["jung"] + d["jong"] for d in lengths], dtype=np.float64)
    res["total_stroke_from_hidden_R2"] = linear_r2(total)

    # 각 58비트 자체가 은닉에서 복원되는가 (정보 보존 상한)
    bit_r2 = []
    A = np.concatenate([H, np.ones((len(H), 1))], axis=1)
    pinv = np.linalg.pinv(A)
    for b in range(58):
        y = X[:, b]
        if y.std() < 1e-9:
            bit_r2.append(None)
            continue
        coef = pinv @ y
        pred = A @ coef
        ss_res = ((y - pred) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        bit_r2.append(float(1.0 - ss_res / max(ss_tot, 1e-12)))
    valid = [v for v in bit_r2 if v is not None]
    res["bit_recovery_from_hidden"] = {
        "per_bit_R2": bit_r2,
        "mean_R2": float(np.mean(valid)),
        "min_R2": float(np.min(valid)),
        "bits_below_0.9": int(sum(v < 0.9 for v in valid)),
        "constant_bits": [i for i, v in enumerate(bit_r2) if v is None],
    }
    return res, H


def s3_axis_significance(H, X, lengths):
    """원리축(획수)이 특별한가 — 임의 선형결합과 비교."""
    rng = np.random.default_rng(0)
    total = np.asarray([d["cho"] + d["jung"] + d["jong"] for d in lengths], dtype=np.float64)

    A = np.concatenate([H, np.ones((len(H), 1))], axis=1)
    pinv = np.linalg.pinv(A)

    def r2(y):
        coef = pinv @ y
        pred = A @ coef
        return float(1.0 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))

    real = r2(total)
    # 대조: 58비트의 임의 가중합 (같은 종류의 선형 통계량)
    null = []
    for _ in range(200):
        w = rng.normal(size=58)
        y = X @ w
        null.append(r2(y))
    null = np.asarray(null)
    return {
        "stroke_axis_R2": real,
        "random_linear_axis_R2": {
            "mean": float(null.mean()), "p05": float(np.percentile(null, 5)),
            "p95": float(np.percentile(null, 95)), "max": float(null.max()),
        },
        "stroke_beats_random_p95": bool(real > np.percentile(null, 95)),
    }


def main():
    payload = torch.load(CKPT, map_location="cpu", weights_only=False)
    ms = payload["model_state"]
    table = ms["glim_emb.struct_table"].float().numpy()
    P = ms["glim_emb.net.0.weight"].float().numpy()
    bias = ms["glim_emb.net.0.bias"].float().numpy()
    ln_w = ms["glim_emb.net.1.weight"].float().numpy()
    ln_b = ms["glim_emb.net.1.bias"].float().numpy()
    vocab = list(payload["vocab_chars"])

    s0 = s0_jamo_level()
    s1, rows, lengths = s1_frame_level(table, vocab)
    s2, H = s2_projection(table, P, bias, ln_w, ln_b, rows, lengths)
    s3 = s3_axis_significance(H, table[rows].astype(np.float64), lengths)

    result = {"S0_jamo": s0, "S1_frame": s1, "S2_projection": s2, "S3_axis": s3}
    io.open(OUT, "w", encoding="utf-8").write(
        json.dumps(result, ensure_ascii=False, indent=2, default=float) + "\n"
    )

    print("=" * 62)
    print("S0. 자모 — 원리가 비트에 있는가")
    p1 = s0["P1_stroke_addition"]
    print(f"  가획쌍 길이증가: {p1['grew_fraction']:.0%} ({len(p1['pairs'])}쌍)")
    for x in p1["pairs"]:
        mark = "O" if x["grew"] else "X"
        print(f"    {mark} {x['pair']:<10} {x['base_len']:>2} -> {x['derived_len']:>2}")
    p2 = s0["P2_stroke_type"]
    print(f"  자음 19개 중 서로 다른 (수평,수직) 조합: {p2['distinct_xy_profiles']}")
    if p2["xy_count_collisions"]:
        print(f"  같은 획조합 충돌: {p2['xy_count_collisions']}")

    print("\nS1. 58비트 프레임 — 획수가 남는가")
    for part in ("cho", "jung", "jong"):
        d = s1[f"{part}_length_recovery"]
        print(f"  {part:<5} prefix R2 {d['from_length_prefix_R2']:.4f} | "
              f"slot R2 {d['from_slot_payload_R2']:.4f}")

    print("\nS2. 학습 사영 통과 후")
    for part in ("cho", "jung", "jong"):
        print(f"  {part} 길이 복원 R2: {s2[f'{part}_length_from_hidden_R2']:.4f}")
    print(f"  총 획수 복원 R2: {s2['total_stroke_from_hidden_R2']:.4f}")
    br = s2["bit_recovery_from_hidden"]
    print(f"  58비트 복원: 평균 R2 {br['mean_R2']:.4f}, 최소 {br['min_R2']:.4f}, "
          f"0.9미만 {br['bits_below_0.9']}개, 상수비트 {br['constant_bits']}")

    print("\nS3. 원리축이 특별한가")
    print(f"  획수축 R2 {s3['stroke_axis_R2']:.4f}")
    r = s3["random_linear_axis_R2"]
    print(f"  임의축 R2 평균 {r['mean']:.4f} p95 {r['p95']:.4f} 최대 {r['max']:.4f}")
    print(f"  획수축이 임의축 p95를 넘는가: {s3['stroke_beats_random_p95']}")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
