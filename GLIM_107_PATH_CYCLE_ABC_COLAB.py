#!/usr/bin/env python3
"""GLIM107: 1=경로 / 0=순환 가설을 A·B·C 세 팔로 가른다.

가설
----
1차원의 연결된 콤팩트 다양체는 경계가 있으면 구간이고 없으면 원이다.
`ㅣ` 를 열린 경로(전달·변화), `ㅇ` 을 닫힌 순환(보존·되먹임)으로 읽으면
비트열이 값이 아니라 상태전이 문법이 된다는 것이 가설이다.

    1 = 경로 = 상태를 통과시킨다
    0 = 순환 = 상태를 되먹인다

세 팔
-----
    A  대조군      비트를 평범한 값으로 쓴다 (현행 GLIM)
    B  가설        1=경로, 0=순환 게이트로 쓴다
    C  뒤집기      1=순환, 0=경로  ← 이 팔이 핵심이다

C 가 필요한 이유는 하나다. B 가 A 를 이겨도 그것만으로는 "게이트를 하나 더
붙여서 좋아졌다" 와 구분되지 않는다. B 가 A 뿐 아니라 C 까지 이겨야
`1=ㅣ, 0=ㅇ` 이라는 특정 대응 자체가 귀납편향을 가진다는 증거가 된다.
B 와 C 는 파라미터 수와 연산량이 완전히 같고 부호만 반대다.

패딩 수리 — 이게 없으면 실험이 성립하지 않는다
-----------------------------------------------
현행 58비트에서 0 의 77% 는 언어가 아니라 슬롯 제로패딩이다.

    자모 비트열 안의 진짜 0 (ㅇ, ㅗ, ㅜ …)   평균  6.1 개
    슬롯 제로패딩                            평균 20.9 개

그대로 `0=순환` 을 걸면 순환 연산자의 대부분이 빈칸에서 나온다. 실제로
'아'(0이 52개)가 '강'(48개)보다 순환을 더 많이 갖게 되는데 이는 인코딩
부작용이지 언어가 아니다. 그래서 이 파일은 패딩 자리를 0 도 1 도 아닌
제3상태로 분리하고, 게이트는 페이로드 비트에만 건다.

    payload 마스크 m ∈ {0,1}^58   패딩이면 0
    게이트는 m 이 1 인 자리에서만 작동한다

이렇게 하면 남은 0 은 전부 진짜 ㅇ 계열이고, A·B·C 가 같은 정보를 보되
해석만 달라진다.

본체
----
글림60(=글림50 학습 본체)을 그대로 쓴다. 바뀌는 것은 입력 사영 한 층뿐이며
RWKV·옵티마이저·평가는 손대지 않는다.

판정 (사전 등록)
----------------
    B < A  이고  B < C  이며 두 격차 모두 0.010 BPC 이상   → 대응 성립
    B < A  이지만 B ≈ C                                    → 게이트 효과일 뿐, 대응은 무관
    B ≈ A                                                  → 기각
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_105_SCALING_CURVE_COLAB as G

ARMS = ("A_PLAIN", "B_PATH1_CYCLE0", "C_FLIPPED")
SEQ_LEN = 512
BATCH_SIZE = 64
LR = 8e-4
WEIGHT_DECAY = 0.01
WARMUP = 200
GRAD_CLIP = 0.5
EVAL_EVERY = 250
EVAL_WINDOWS = 256
SEED = 107_001
TRAIN_CHARS = 30_000_000
VAL_CHARS = 3_000_000
GATE_MARGIN = 0.010

CHOSUNG_LIST = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
JUNGSUNG_LIST = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
JONGSUNG_LIST = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
CONSONANT_BITS = {
    'ㄱ':'1011','ㄲ':'10111011','ㄴ':'1110','ㄷ':'101110','ㄸ':'101110101110',
    'ㄹ':'1011101110','ㅁ':'11101110','ㅂ':'11111010','ㅃ':'1111101011111010',
    'ㅅ':'1111','ㅆ':'11111111','ㅇ':'0','ㅈ':'101111','ㅉ':'101111101111',
    'ㅊ':'11101111','ㅋ':'101011','ㅌ':'10111010','ㅍ':'10111110','ㅎ':'11100',
}
VOWEL_BITS = {
    'ㅏ':'1111','ㅐ':'111111','ㅑ':'11111111','ㅒ':'1111111111',
    'ㅓ':'1110','ㅔ':'111011','ㅕ':'11101110','ㅖ':'1110111011',
    'ㅗ':'1000','ㅘ':'10001111','ㅙ':'1000111111','ㅚ':'100011',
    'ㅛ':'10001000','ㅜ':'1001','ㅝ':'10011110','ㅞ':'1001111011',
    'ㅟ':'100111','ㅠ':'10011001','ㅡ':'10','ㅢ':'1011','ㅣ':'11',
}
for _k, (_a, _b) in {'ㄳ':('ㄱ','ㅅ'),'ㄵ':('ㄴ','ㅈ'),'ㄶ':('ㄴ','ㅎ'),'ㄺ':('ㄹ','ㄱ'),
                     'ㄻ':('ㄹ','ㅁ'),'ㄼ':('ㄹ','ㅂ'),'ㄽ':('ㄹ','ㅅ'),'ㄾ':('ㄹ','ㅌ'),
                     'ㄿ':('ㄹ','ㅍ'),'ㅀ':('ㄹ','ㅎ'),'ㅄ':('ㅂ','ㅅ')}.items():
    CONSONANT_BITS[_k] = CONSONANT_BITS[_a] + CONSONANT_BITS[_b]

CHO_LEN_B, CHO_SLOT = 5, 16
JUNG_LEN_B, JUNG_SLOT = 4, 10
JONG_LEN_B, JONG_SLOT = 5, 18
STRUCT_DIM = 58


def payload_mask(ch: str) -> np.ndarray:
    """58비트 중 실제 자모가 채운 자리만 1. 제로패딩과 길이 프리픽스는 0.

    길이 프리픽스도 제외하는 이유: 그 비트들은 자모의 획이 아니라 메타데이터라
    경로/순환 해석의 대상이 아니다.
    """
    m = np.zeros(STRUCT_DIM, dtype=np.float32)
    if len(ch) != 1:
        return m
    code = ord(ch) - 0xAC00
    if code < 0 or code > 11171:
        return m
    ci, ji, ti = code // (21 * 28), (code % (21 * 28)) // 28, code % 28
    cb = CONSONANT_BITS[CHOSUNG_LIST[ci]]
    jb = VOWEL_BITS[JUNGSUNG_LIST[ji]]
    tb = CONSONANT_BITS[JONGSUNG_LIST[ti]] if JONGSUNG_LIST[ti] else ''
    off = CHO_LEN_B
    m[off:off + len(cb)] = 1.0
    off += CHO_SLOT + JUNG_LEN_B
    m[off:off + len(jb)] = 1.0
    off += JUNG_SLOT + JONG_LEN_B
    m[off:off + len(tb)] = 1.0
    return m


def build_mask_table(chars: list[str]) -> torch.Tensor:
    rows = [np.zeros(STRUCT_DIM, dtype=np.float32)]      # 0번은 UNK
    rows += [payload_mask(c) for c in chars]
    return torch.from_numpy(np.stack(rows))


class PathCycleProjection(nn.Module):
    """입력 사영. arm 에 따라 경로/순환 게이트를 건다.

    A 는 현행과 동일한 한 층 사영이다.
    B 와 C 는 페이로드 비트를 두 갈래로 갈라 각각 다른 사영을 태우고 합친다.
    갈리는 기준만 반대이며 파라미터 수와 연산량은 같다.

        B :  경로 = (bit == 1),  순환 = (bit == 0)
        C :  경로 = (bit == 0),  순환 = (bit == 1)

    순환 갈래는 이전 상태를 되먹이는 통로로 쓰고(고리),
    경로 갈래는 현재 입력을 통과시키는 통로로 쓴다(구간).
    """

    def __init__(self, table: torch.Tensor, mask: torch.Tensor, arm: str) -> None:
        super().__init__()
        self.arm = arm
        self.register_buffer("table", table.clone())
        self.register_buffer("mask", mask.clone())
        h = G.HIDDEN
        if arm == "A_PLAIN":
            self.lin = nn.Linear(STRUCT_DIM, h)
        else:
            self.path = nn.Linear(STRUCT_DIM, h)
            self.cycle = nn.Linear(STRUCT_DIM, h)
            self.mix = nn.Parameter(torch.zeros(h))     # 0 이면 순환 기여 0 에서 출발
        self.ln = nn.LayerNorm(h)
        self.drop = nn.Dropout(G.DROPOUT)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        bits = self.table[ids]
        if self.arm == "A_PLAIN":
            return self.drop(self.ln(self.lin(bits)))
        m = self.mask[ids]
        if self.arm == "B_PATH1_CYCLE0":
            path_bits = bits * m
            cycle_bits = (1.0 - bits) * m
        else:                                            # C_FLIPPED
            path_bits = (1.0 - bits) * m
            cycle_bits = bits * m
        h = self.path(path_bits) + torch.sigmoid(self.mix) * self.cycle(cycle_bits)
        return self.drop(self.ln(h))


class PathCycleLM(nn.Module):
    def __init__(self, table: torch.Tensor, mask: torch.Tensor, arm: str) -> None:
        super().__init__()
        vocab = int(table.shape[0])
        self.emb = PathCycleProjection(table, mask, arm)
        self.blocks = nn.ModuleList(
            [G.RWKVBlock(G.HIDDEN, G.DROPOUT, G.SCAN_CHUNK)
             for _ in range(G.N_LAYERS)]
        )
        self.head = nn.Linear(G.HIDDEN, vocab)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


def seed_all(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, ids, starts, device) -> dict[str, float]:
    model.eval()
    third = SEQ_LEN // 3
    tot = np.zeros(4)
    cnt = np.zeros(4)
    for a in range(0, len(starts), BATCH_SIZE):
        c = starts[a:a + BATCH_SIZE]
        x = torch.from_numpy(np.stack([ids[s:s + SEQ_LEN] for s in c])).long().to(device)
        y = torch.from_numpy(np.stack([ids[s + 1:s + SEQ_LEN + 1] for s in c])).long().to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                             y.reshape(-1), reduction="none").view(y.shape)
        tot[0] += ce.sum().item();                     cnt[0] += ce.numel()
        tot[1] += ce[:, :third].sum().item();          cnt[1] += ce[:, :third].numel()
        tot[2] += ce[:, third:2 * third].sum().item(); cnt[2] += ce[:, third:2 * third].numel()
        tot[3] += ce[:, 2 * third:].sum().item();      cnt[3] += ce[:, 2 * third:].numel()
        del logits, ce
    model.train()
    ce_all = tot[0] / cnt[0]
    return {"ce": float(ce_all), "bpc": float(ce_all / math.log(2)),
            "ce_front": float(tot[1] / cnt[1]), "ce_mid": float(tot[2] / cnt[2]),
            "ce_back": float(tot[3] / cnt[3])}


def judge(book: dict[str, dict]) -> dict[str, Any]:
    a, b, c = (book[k]["bpc"] for k in ARMS)
    beats_a, beats_c = a - b, c - b
    if beats_a >= GATE_MARGIN and beats_c >= GATE_MARGIN:
        d = "PROMOTE_PATH_CYCLE_MAPPING"
        t = "B 가 A 와 C 를 모두 이겼다 — 1=ㅣ, 0=ㅇ 대응 자체가 편향을 가진다"
    elif beats_a >= GATE_MARGIN:
        d = "GATE_EFFECT_ONLY"
        t = "B 가 A 는 이겼지만 C 와 비슷하다 — 게이트를 더한 효과일 뿐, 대응은 무관"
    else:
        d = "STOP_PATH_CYCLE"
        t = "B 가 A 를 못 이겼다 — 기각"
    return {"B_beats_A": beats_a, "B_beats_C": beats_c,
            "decision": d, "text": t}


def report(step: int, book: dict[str, dict], elapsed: float) -> dict[str, Any]:
    print(f"\n{'=' * 74}")
    print(f"[ABC] step {step:,}   경과 {elapsed / 60:.1f}분   (BPC, 낮을수록 좋다)")
    print("=" * 74)
    for k in ARMS:
        v = book.get(k)
        if v:
            print(f"  {k:16s} BPC {v['bpc']:.4f}   back_ce {v['back_ce']:.4f}")
    if all(k in book for k in ARMS):
        j = judge(book)
        print(f"\n  B가 A보다 {j['B_beats_A']:+.4f}   B가 C보다 {j['B_beats_C']:+.4f}"
              f"   (게이트 {GATE_MARGIN:+.3f})")
        print(f"  {j['decision']}")
        print(f"  {j['text']}")
        print("=" * 74 + "\n", flush=True)
        return j
    print("=" * 74 + "\n", flush=True)
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/content/drive/MyDrive/korean_corpus2.txt")
    ap.add_argument("--checkpoint",
                    default="/content/drive/MyDrive/GLIM50/"
                            "glim_50_finite_role_replay_2g_ep1.pt")
    ap.add_argument("--output-dir", default="/content/drive/MyDrive/GLIM107")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[START] GLIM107 device={device} "
          f"{torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    table = payload["model_state"]["glim_emb.struct_table"].float().contiguous()
    chars = payload["vocab_chars"]
    mask = build_mask_table(list(chars))
    if mask.shape != table.shape:
        raise RuntimeError(f"마스크 형상 불일치 {tuple(mask.shape)} vs {tuple(table.shape)}")

    used = table * mask
    print(f"[CONTRACT] vocab={len(chars) + 1} table={tuple(table.shape)}")
    print(f"[MASK] 페이로드 자리 평균 {float(mask.sum(1).mean()):.2f}비트 / 58")
    print(f"[MASK] 페이로드 안 1 평균 {float(used.sum(1).mean()):.2f}  "
          f"0 평균 {float((mask - used).sum(1).mean()):.2f}   "
          f"(패딩 {float((1 - mask).sum(1).mean()):.2f} 는 제외됨)")

    need = TRAIN_CHARS + VAL_CHARS
    buf, got = [], 0
    with open(args.corpus, encoding="utf-8", errors="ignore") as f:
        while got < need:
            blk = f.read(8_000_000)
            if not blk:
                break
            buf.append(blk)
            got += len(blk)
    text = "".join(buf)[:need]
    del buf
    lookup = np.zeros(0x110000, dtype=np.int32)
    for i, ch in enumerate(chars, start=1):
        lookup[ord(ch)] = i
    ids = lookup[np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)]
    del text
    train_ids, val_ids = ids[:TRAIN_CHARS], ids[TRAIN_CHARS:]
    print(f"[DATA] train={len(train_ids):,} val={len(val_ids):,}")

    rng = np.random.default_rng(SEED)
    starts = np.arange(0, TRAIN_CHARS - SEQ_LEN - 1, SEQ_LEN, dtype=np.int64)
    rng.shuffle(starts)
    val_starts = np.linspace(0, len(val_ids) - SEQ_LEN - 2, EVAL_WINDOWS, dtype=np.int64)

    arms: dict[str, dict] = {}
    for name in ARMS:
        seed_all(SEED)
        model = PathCycleLM(table, mask, name).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR,
                                weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / WARMUP))
        arms[name] = {"model": model, "opt": opt, "sched": sched, "skipped": 0}
        print(f"[ARM] {name:16s} 파라미터 {sum(p.numel() for p in model.parameters()):,}")

    book: dict[str, dict] = {}
    history: list[dict] = []
    ptr = 0
    t0 = time.time()
    for step in range(1, args.max_steps + 1):
        if ptr + BATCH_SIZE > len(starts):
            rng.shuffle(starts)
            ptr = 0
        sel = starts[ptr:ptr + BATCH_SIZE]
        ptr += BATCH_SIZE
        x = torch.from_numpy(np.stack([train_ids[s:s + SEQ_LEN] for s in sel])).long().to(device)
        y = torch.from_numpy(np.stack([train_ids[s + 1:s + SEQ_LEN + 1] for s in sel])).long().to(device)
        for name, ar in arms.items():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = ar["model"](x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
            if not torch.isfinite(loss):
                ar["skipped"] += 1
                ar["opt"].zero_grad(set_to_none=True)
                continue
            ar["opt"].zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(ar["model"].parameters(), GRAD_CLIP)
            if not torch.isfinite(gn):
                ar["skipped"] += 1
                ar["opt"].zero_grad(set_to_none=True)
                continue
            ar["opt"].step()
            ar["sched"].step()
            ar["last"] = float(loss.item())
            del logits, loss
        del x, y

        if step % 50 == 0:
            el = time.time() - t0
            msg = "  ".join(f"{k.split('_')[0]}={arms[k].get('last', float('nan')):.3f}"
                            for k in ARMS)
            print(f"[TRAIN] step={step:,}/{args.max_steps:,}  {msg}  "
                  f"{step / el:.3f} it/s  eta={(args.max_steps - step) / max(step / el, 1e-9) / 60:.0f}m",
                  flush=True)

        if step % args.eval_every == 0 or step == args.max_steps:
            for name, ar in arms.items():
                m = evaluate(ar["model"], val_ids, val_starts, device)
                book[name] = {"bpc": m["bpc"], "back_ce": m["ce_back"],
                              "ce": m["ce"], "skipped": ar["skipped"]}
            j = report(step, book, time.time() - t0)
            history.append({"step": step, "book": {k: dict(v) for k, v in book.items()}, **j})
            (out / "GLIM107_ABC.json").write_text(
                json.dumps({"experiment": "GLIM107_PATH_CYCLE_ABC",
                            "arms": list(ARMS), "seq_len": SEQ_LEN,
                            "batch_size": BATCH_SIZE, "train_chars": TRAIN_CHARS,
                            "seed": SEED, "gate_margin": GATE_MARGIN,
                            "latest": book, "history": history},
                           ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[FINAL] {out / 'GLIM107_ABC.json'}")


if __name__ == "__main__":
    main()
