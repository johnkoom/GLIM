#!/usr/bin/env python3
"""GLIM 캐시 사다리 + 인덕션 천장 스카우트 (CPU 전용, 학습 없음).

질문 두 개를 한 판에 잰다.

  [1] 캐시 LM: 카운트 백오프 사다리에 GLIM 존 마스크 단(rung)을 끼우면
      순수 빈도 백오프보다 BPC가 내려가는가? (kNN-LM/포인터 계열의
      데이터스토어를 글림 코드가 싸게 만드는가의 사전 검증)
  [2] 인덕션 천장: 봉인 창에서 "앞 문맥의 같은 키 뒤에 온 글자"를 그대로
      복사하면 몇 %나 맞는가? 존 마스크 키가 exact 키보다 복사 가능
      범위를 얼마나 늘리는가? (카피 채널을 학습하기 전의 오라클 상한)

데이터: glim_61_corpus_cache_50m.npz (61/62와 동일한 50M 학습 / 2M 봉인).
학습 없음. torch 없음. GPU 없음. 카운팅과 정렬만.

사다리 (rung = (문맥길이 k, 마스크)):
  E_k: k글자 전부 exact
  J_k: 직전 1글자 exact + 나머지 k-1글자 종성 존(35:58) 마스크   ← GLIM 후보
  R_k: 직전 1글자 exact + 나머지 k-1글자 랜덤 22비트 마스크      ← 소유권 대조
  (직전 글자는 항상 exact — 은/는, 이/가 같은 받침 조건을 보존한다)

  NAIVE  = [E4, E3, E2, E1]
  GLIM   = [E4, J4, E3, J3, E2, J2, E1]
  CONTROL= [E4, R4, E3, R3, E2, R2, E1]

확률은 Witten-Bell 보간으로 아래 단부터 접어 올린다. 유니그램 바닥은
uniform(1/V)과 WB 보간.

사전 등록 판정 (점수 개봉 전 확정):
  cache_glim_pass  : BACKOFF_ACTIVE(E4 미적중) 구간에서
                     BPC(GLIM) <= BPC(NAIVE) - 0.010
  ownership_pass   : 같은 구간에서 BPC(GLIM) <= BPC(CONTROL) - 0.005
  copy_struct_pass : 창 4096에서 (J2 복사정답률 - E2 복사정답률) >= +0.005
                     또는 (J3 - E3) >= +0.005   (복사 채널의 GLIM 고유 증분)

금지 해석:
  - 이 판의 BPC는 카운트 모델 단독 성적이다. 신경망 로짓 보간 성적이 아니다.
  - 50M/2M 숫자다. 글림60 2.91257(2G)과 비교하지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

실험이름 = "GLIM_CACHE_LADDER_SCOUT_CPU"
캐시경로 = Path(__file__).resolve().with_name("glim_61_corpus_cache_50m.npz")
결과경로 = Path(__file__).resolve().with_name("glim_cache_ladder_scout_results.json")

VOCAB_MULT = 4096          # kv 결합 키: key*4096 + next_id (vocab < 4096 확인함)
COPY_WINDOW = 4096
TAIL_CUTOFF = 115          # 62와 동일한 꼬리 정의 (학습빈도 <= 115)
RNG_SEED = 108_001

# 58비트 존 (원리 감사 S1과 동일)
CHO_ZONE = (0, 21)
JONG_ZONE = (35, 58)
CONSTANT_BITS = {18, 20, 24, 25, 57}   # 103 감사: 상수 패딩 비트

# ── 61과 동일한 58비트 인코더 (torch 없이 재현, GLIM_61 lines 99~159) ──
CHOSUNG = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
JUNGSUNG = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
JONGSUNG = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
CON = {
    'ㄱ':'1011','ㄲ':'10111011','ㄴ':'1110','ㄷ':'101110','ㄸ':'101110101110',
    'ㄹ':'1011101110','ㅁ':'11101110','ㅂ':'11111010','ㅃ':'1111101011111010',
    'ㅅ':'1111','ㅆ':'11111111','ㅇ':'0','ㅈ':'101111','ㅉ':'101111101111',
    'ㅊ':'11101111','ㅋ':'101011','ㅌ':'10111010','ㅍ':'10111110','ㅎ':'11100',
}
VOW = {
    'ㅏ':'1111','ㅐ':'111111','ㅑ':'11111111','ㅒ':'1111111111',
    'ㅓ':'1110','ㅔ':'111011','ㅕ':'11101110','ㅖ':'1110111011',
    'ㅗ':'1000','ㅘ':'10001111','ㅙ':'1000111111','ㅚ':'100011',
    'ㅛ':'10001000','ㅜ':'1001','ㅝ':'10011110','ㅞ':'1001111011',
    'ㅟ':'100111','ㅠ':'10011001','ㅡ':'10','ㅢ':'1011','ㅣ':'11',
}
for _k, (_a, _b) in {'ㄳ':('ㄱ','ㅅ'),'ㄵ':('ㄴ','ㅈ'),'ㄶ':('ㄴ','ㅎ'),'ㄺ':('ㄹ','ㄱ'),
                     'ㄻ':('ㄹ','ㅁ'),'ㄼ':('ㄹ','ㅂ'),'ㄽ':('ㄹ','ㅅ'),'ㄾ':('ㄹ','ㅌ'),
                     'ㄿ':('ㄹ','ㅍ'),'ㅀ':('ㄹ','ㅎ'),'ㅄ':('ㅂ','ㅅ')}.items():
    CON[_k] = CON[_a] + CON[_b]


def bits58(ch: str) -> np.ndarray:
    out = np.zeros(58, dtype=np.uint8)
    if len(ch) != 1:
        return out
    code = ord(ch) - 0xAC00
    if 0 <= code <= 11171:
        cb = CON[CHOSUNG[code // (21 * 28)]]
        jb = VOW[JUNGSUNG[(code % (21 * 28)) // 28]]
        tb_j = JONGSUNG[code % 28]
        tb = CON[tb_j] if tb_j else ''
        s = (format(len(cb), '05b') + cb.ljust(16, '0')
             + format(len(jb), '04b') + jb.ljust(10, '0')
             + format(len(tb), '05b') + tb.ljust(18, '0'))
    else:
        s = '0' * 5 + format(min(ord(ch), 0x10FFFF), '021b') + '0' * (58 - 5 - 21)
    out[:] = [int(b) for b in s]
    return out


def frame_hash(frame: np.ndarray, mask: np.ndarray | None) -> int:
    f = frame.copy()
    if mask is not None:
        f[mask] = 0
    return int.from_bytes(hashlib.blake2b(f.tobytes(), digest_size=8).digest(), 'little')


def build_char_hashes(chars: list[str], rng: np.random.Generator) -> dict[str, np.ndarray]:
    frames = np.stack([bits58(c) for c in chars])
    jong_mask = np.zeros(58, dtype=bool)
    jong_mask[JONG_ZONE[0]:JONG_ZONE[1]] = True

    informative = sorted(set(range(58)) - CONSTANT_BITS)
    jong_informative = sum(1 for b in range(*JONG_ZONE) if b not in CONSTANT_BITS)  # 22
    rand_bits = rng.choice(np.array(informative), size=jong_informative, replace=False)
    rand_mask = np.zeros(58, dtype=bool)
    rand_mask[rand_bits] = True

    tables = {}
    for name, mask in (("exact", None), ("jong", jong_mask), ("rand", rand_mask)):
        tables[name] = np.array(
            [frame_hash(frames[i], mask) for i in range(len(chars))], dtype=np.uint64
        )
    tables["_rand_bits"] = np.sort(rand_bits)
    return tables


# 위치별 곱수 (홀수 고정 상수 — 자리 구분용)
POS_MULT = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F,
                     0x165667B19E3779F9, 0x27D4EB2F165667C5], dtype=np.uint64)


def context_keys(ids: np.ndarray, k: int, recent_tbl: np.ndarray,
                 older_tbl: np.ndarray, offset: int | None = None) -> np.ndarray:
    """위치 t의 키 = 직전 k글자. i=1(직전)은 recent_tbl, i>=2는 older_tbl.
    offset(기본 k) 이후 위치만. 인덱스 j는 위치 t=j+offset 의 문맥.

    키는 상위 52비트로 줄인다: kv = key*4096 + next 가 uint64 안에서
    넘치지 않아야 kv//4096 == key 가 성립한다 (안 줄이면 조회 불일치)."""
    if offset is None:
        offset = k
    n = len(ids) - offset
    key = np.zeros(n, dtype=np.uint64)
    for i in range(1, k + 1):
        tbl = recent_tbl if i == 1 else older_tbl
        seg = ids[offset - i: offset - i + n]
        key += tbl[seg] * POS_MULT[i - 1]
    return key >> np.uint64(12)


def sorted_lookup(sorted_keys: np.ndarray, values: np.ndarray,
                  queries: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(sorted_keys, queries)
    idx_c = np.minimum(idx, len(sorted_keys) - 1)
    hit = (idx < len(sorted_keys)) & (sorted_keys[idx_c] == queries)
    out = np.zeros(len(queries), dtype=np.int64)
    out[hit] = values[idx_c[hit]]
    return out


class Rung:
    """한 단: 학습 카운트 요약 + 검증 위치별 (c_kv, c_ctx, T_ctx)."""

    def __init__(self, name: str, train_ids: np.ndarray, k: int,
                 recent: np.ndarray, older: np.ndarray) -> None:
        self.name, self.k = name, k
        key = context_keys(train_ids, k, recent, older)
        nxt = train_ids[k:].astype(np.uint64)
        kv = key * np.uint64(VOCAB_MULT) + nxt
        del key
        kv.sort()
        self.u_kv, self.c_kv = np.unique(kv, return_counts=True)
        del kv
        grp = self.u_kv // np.uint64(VOCAB_MULT)
        self.u_k, first = np.unique(grp, return_index=True)
        counts = np.add.reduceat(self.c_kv, first)
        types = np.diff(np.append(first, len(self.u_kv)))
        self.c_k = counts
        self.t_k = types
        del grp

    def stats_for(self, val_ids: np.ndarray, recent: np.ndarray,
                  older: np.ndarray, offset: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """val 위치 t=offset.. 의 (c_kv, c_ctx, T_ctx). offset은 최대 문맥길이."""
        key = context_keys(val_ids, self.k, recent, older, offset)
        kv = key * np.uint64(VOCAB_MULT) + val_ids[offset:].astype(np.uint64)
        c_ctx = sorted_lookup(self.u_k, self.c_k, key)
        t_ctx = sorted_lookup(self.u_k, self.t_k, key)
        c_kv = sorted_lookup(self.u_kv, self.c_kv, kv)
        return c_kv, c_ctx, t_ctx


def witten_bell_fold(rung_stats: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                     p_base: np.ndarray) -> np.ndarray:
    """사다리 아래 단부터 WB 보간으로 접어 올린다. rung_stats는 [최하단..최상단] 순."""
    p = p_base
    for c_kv, c_ctx, t_ctx in rung_stats:
        denom = c_ctx + t_ctx
        seen = denom > 0
        p_new = p.copy()
        p_new[seen] = (c_kv[seen] + t_ctx[seen] * p[seen]) / denom[seen]
        p = p_new
    return p


def bpc_of(p: np.ndarray, subset: np.ndarray | None = None) -> float:
    q = p if subset is None else p[subset]
    q = np.clip(q, 1e-12, 1.0)
    return float((-np.log2(q)).mean()) if len(q) else float("nan")


def copy_ceiling(val_ids: np.ndarray, k: int, recent: np.ndarray,
                 older: np.ndarray, offset: int, window: int) -> dict[str, float]:
    """봉인 창 안 인덕션 오라클: 같은 키의 직전 등장 위치 s의 다음 글자를 복사."""
    key = context_keys(val_ids, k, recent, older, offset)
    n = len(key)
    order = np.argsort(key, kind="stable")
    sk = key[order]
    same_prev = np.zeros(n, dtype=bool)
    same_prev[1:] = sk[1:] == sk[:-1]
    prev_pos = np.full(n, -1, dtype=np.int64)
    prev_pos[order[1:]] = np.where(same_prev[1:], order[:-1], -1)
    has = prev_pos >= 0
    in_win = has & ((np.arange(n) - prev_pos) <= window)
    tgt = val_ids[offset:]
    pred = np.where(in_win, tgt[np.maximum(prev_pos, 0)], -1)
    correct = in_win & (pred == tgt)
    return {
        "coverage": float(in_win.mean()),
        "acc_on_covered": float(correct[in_win].mean()) if in_win.any() else 0.0,
        "covered_correct": float(correct.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="train 2M / val 200k")
    ap.add_argument("--output", type=Path, default=결과경로)
    args = ap.parse_args()

    t0 = time.time()
    z = np.load(캐시경로, allow_pickle=True)
    train = z["train"].astype(np.int64)
    val = z["val"].astype(np.int64)
    chars = list(z["chars"])
    if args.smoke:
        train, val = train[:2_000_000], val[:200_000]
    V = len(chars)
    assert V < VOCAB_MULT
    print(f"[데이터] 어휘 {V:,} | 학습 {len(train):,} | 검증 {len(val):,}")

    rng = np.random.default_rng(RNG_SEED)
    H = build_char_hashes(chars, rng)
    print(f"[마스크] jong zone {JONG_ZONE} | rand bits {H['_rand_bits'].tolist()}")

    # ── 유니그램 바닥 (WB vs uniform) ──
    uni_counts = np.bincount(train, minlength=V).astype(np.float64)
    N = uni_counts.sum()
    T_uni = float((uni_counts > 0).sum())
    p_uni_tbl = (uni_counts + T_uni * (1.0 / V)) / (N + T_uni)

    KMAX = 4
    tgt = val[KMAX:]
    p_base = p_uni_tbl[tgt]

    # ── 단 만들기 (학습 카운트) ──
    specs = {}
    for k in (1, 2, 3, 4):
        specs[f"E{k}"] = (k, H["exact"], H["exact"])
    for k in (2, 3, 4):
        specs[f"J{k}"] = (k, H["exact"], H["jong"])
        specs[f"R{k}"] = (k, H["exact"], H["rand"])

    stats: dict[str, tuple] = {}
    for name, (k, rec, old) in specs.items():
        ts = time.time()
        r = Rung(name, train, k, rec, old)
        stats[name] = r.stats_for(val, rec, old, KMAX)
        print(f"[단] {name}: 문맥 {len(r.u_k):,}종 kv {len(r.u_kv):,}종 "
              f"({time.time() - ts:.1f}s)")
        del r  # 50M에서 단 10개를 다 들고 있으면 램이 터진다

    ladders = {
        "NAIVE": ["E1", "E2", "E3", "E4"],
        "GLIM": ["E1", "J2", "E2", "J3", "E3", "J4", "E4"],
        "CONTROL": ["E1", "R2", "E2", "R3", "E3", "R4", "E4"],
    }

    # 부분집합
    c_e4_ctx = stats["E4"][1]
    backoff_active = c_e4_ctx == 0
    tail = uni_counts[tgt] <= TAIL_CUTOFF

    results: dict = {"ladders": {}}
    for lname, order in ladders.items():
        p = witten_bell_fold([stats[r] for r in order], p_base)
        results["ladders"][lname] = {
            "bpc_all": bpc_of(p),
            "bpc_backoff_active": bpc_of(p, backoff_active),
            "bpc_tail": bpc_of(p, tail),
        }
        print(f"[사다리] {lname}: all {results['ladders'][lname]['bpc_all']:.4f} | "
              f"backoff {results['ladders'][lname]['bpc_backoff_active']:.4f} | "
              f"tail {results['ladders'][lname]['bpc_tail']:.4f}")

    # ── 인덕션 천장 ──
    copy_res = {}
    for name in ("E2", "E3", "J2", "J3", "R2", "R3"):
        k, rec, old = specs[name]
        copy_res[name] = copy_ceiling(val, k, rec, old, KMAX, COPY_WINDOW)
        print(f"[복사] {name}: cover {copy_res[name]['coverage']:.4f} "
              f"acc {copy_res[name]['acc_on_covered']:.4f} "
              f"covered_correct {copy_res[name]['covered_correct']:.4f}")

    # ── 판정 (사전 등록) ──
    L = results["ladders"]
    d_naive = L["NAIVE"]["bpc_backoff_active"] - L["GLIM"]["bpc_backoff_active"]
    d_ctrl = L["CONTROL"]["bpc_backoff_active"] - L["GLIM"]["bpc_backoff_active"]
    d_copy2 = copy_res["J2"]["covered_correct"] - copy_res["E2"]["covered_correct"]
    d_copy3 = copy_res["J3"]["covered_correct"] - copy_res["E3"]["covered_correct"]
    d_copy2r = copy_res["J2"]["covered_correct"] - copy_res["R2"]["covered_correct"]
    d_copy3r = copy_res["J3"]["covered_correct"] - copy_res["R3"]["covered_correct"]
    judgment = {
        "delta_backoff_glim_vs_naive": d_naive,
        "delta_backoff_glim_vs_control": d_ctrl,
        "delta_copy_J2_vs_E2": d_copy2,
        "delta_copy_J3_vs_E3": d_copy3,
        "delta_copy_J2_vs_R2": d_copy2r,
        "delta_copy_J3_vs_R3": d_copy3r,
        "cache_glim_pass": bool(d_naive >= 0.010),
        "ownership_pass": bool(d_ctrl >= 0.005),
        "copy_struct_pass": bool(d_copy2 >= 0.005 or d_copy3 >= 0.005),
        # 랜덤 마스크도 커버리지를 늘린다. 존 마스크가 랜덤보다 나아야 구조 소유.
        "copy_owner_pass": bool(d_copy2r >= 0.002 or d_copy3r >= 0.002),
    }
    judgment["verdict"] = (
        "CACHE_LADDER_CANDIDATE" if judgment["cache_glim_pass"] and judgment["ownership_pass"]
        else "STRUCT_MASK_NO_GAIN"
    )

    payload = {
        "experiment": 실험이름,
        "smoke": bool(args.smoke),
        "config": {
            "train_chars": int(len(train)), "val_chars": int(len(val)),
            "vocab": V, "kmax": KMAX, "copy_window": COPY_WINDOW,
            "tail_cutoff": TAIL_CUTOFF, "rng_seed": RNG_SEED,
            "jong_zone": list(JONG_ZONE),
            "rand_mask_bits": H["_rand_bits"].tolist(),
        },
        "subset_sizes": {
            "all": int(len(tgt)),
            "backoff_active": int(backoff_active.sum()),
            "tail": int(tail.sum()),
        },
        "ladders": results["ladders"],
        "copy_ceiling": copy_res,
        "judgment": judgment,
        "elapsed_seconds": time.time() - t0,
    }
    tmp = args.output.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, args.output)
    print(f"\n[판정] {judgment['verdict']}")
    print(f"[저장] {args.output}")


if __name__ == "__main__":
    main()
