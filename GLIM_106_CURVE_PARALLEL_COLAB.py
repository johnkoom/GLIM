#!/usr/bin/env python3
"""GLIM106: 여섯 트랙(10/30/90M x w/s)을 동시에 학습하며 스텝마다 커브를 찍는다.

무엇을 묻나
-----------
절편이 아니라 기울기다. 데이터를 늘릴 때 얼마나 받아먹는가.

GLIM43/44 에서 글림 스택의 기울기는 데이터 2배당 -0.088 BPC 였고 트랜스포머는
-0.196 이었다. 데이터를 부어도 글림이 그만큼 못 먹는다는 뜻이다. 유력한 범인이
문맥 운반이다. GLIM50 체크포인트 실측에서 감쇠 채널의 65% 가 반감기 2토큰 미만,
5~50 토큰 대역은 7.75% 뿐이었다. 긴 관계를 담을 그릇이 없으면 데이터를 부어도
기울기가 서지 않는다.

왜 동시 학습인가
----------------
순차로 여섯 판을 돌리면 마지막 판이 끝나기 전에는 커브가 미완성이다. 여섯 트랙을
같은 스텝씩 나란히 진행시키면 어느 시점에 끊어도 완전한 표가 나오고, 스텝별로
기울기가 어떻게 자라는지도 볼 수 있다.

각 트랙은 자기 데이터에서만 배치를 뽑는다. 같은 스텝 = 같은 계산량이므로,
데이터가 작은 트랙은 같은 자료를 여러 번 보고(과적합 쪽) 큰 트랙은 덜 본다.
그 차이가 곧 흡수력이고, 검증 구간은 여섯 트랙 전부 공통이라 잣대가 같다.

규모를 고르는 기준
------------------
첫 판은 50/100/200M 을 seq1792 batch8 로 돌렸는데, 250스텝에 2,000창밖에
소비하지 못해 세 트랙이 자기 풀의 7% 미만만 보았다. 그 구간에서는 어느 트랙도
같은 자료를 두 번 보지 않으므로 규모 차이가 원리적으로 나타날 수 없고,
실제로 세 규모의 BPC 가 소수점 넷째 자리까지 같게 나왔다.

데이터 크기 효과는 작은 풀이 반복되기 시작해야 드러난다. 그래서 규모를 낮추고
seq 를 줄이고 배치를 키워, 2000스텝 안에서 10M 이 6.6에폭, 30M 이 2.2에폭,
90M 이 0.7에폭이 되도록 맞췄다.

본체
----
GLIM_105_SCALING_CURVE_COLAB.py 를 그대로 임포트해 모델과 데이터 경로를 쓴다.
즉 몸통은 글림60(=글림50 학습 본체) 그대로이고, 이 파일이 더하는 것은
여섯 트랙을 나란히 굴리는 바깥 루프뿐이다.

판정
----
s 기울기가 w 기울기보다 가파르면 감쇠 파라미터화가 데이터 흡수력을 바꾼 것이다.
두 기울기가 나란하면 이득은 절편일 뿐이라 규모를 키워도 격차가 벌어지지 않는다.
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
import torch.nn.functional as F

import GLIM_105_SCALING_CURVE_COLAB as G

# 규모는 3배씩 벌린다. 데이터 크기 효과는 작은 풀이 반복되기 시작해야 나오므로
# 2000스텝 안에서 10M 은 6.6에폭, 30M 은 2.2에폭, 90M 은 0.7에폭이 되도록 잡았다.
# 이전 판(50/100/200M, seq1792, batch8)은 250스텝에 2,000창만 소비해
# 세 트랙이 자기 풀의 7% 미만만 봤고, 그래서 규모 차이가 아예 나타나지 않았다.
SIZES = (10, 30, 90)
MODES = ("w", "s")
SEQ_LEN = 512          # 1792 -> 512. 스캔이 O(seq) 라 스텝이 빨라진다.
BATCH_SIZE = 64        # 8 -> 64. A100 40GB 를 놀리지 않는다. 스텝당 소비 2.3배.
LR = 8e-4
WEIGHT_DECAY = 0.01
WARMUP = 200
GRAD_CLIP = 0.5
LABEL_SMOOTH = 0.0
EVAL_EVERY = 250
EVAL_WINDOWS = 256
SEED = 106_001
SOURCE_CHARS = 90_000_000      # 가장 큰 트랙만큼만 읽는다.
VAL_CHARS = 3_000_000          # 공통 검증 구간 (SOURCE 뒤에 붙는다)


def seed_all(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build(table: torch.Tensor, mode: str, device: torch.device):
    seed_all(SEED)
    G.DECAY_MODE = mode
    model = G.GLIMLongContextLM(table).to(device)
    return model


@torch.no_grad()
def evaluate(model, ids: np.ndarray, starts: np.ndarray,
             device: torch.device) -> dict[str, float]:
    model.eval()
    third = SEQ_LEN // 3
    tot = np.zeros(4)
    cnt = np.zeros(4)
    for a in range(0, len(starts), BATCH_SIZE):
        chunk = starts[a:a + BATCH_SIZE]
        x = torch.from_numpy(
            np.stack([ids[s:s + SEQ_LEN] for s in chunk])).long().to(device)
        y = torch.from_numpy(
            np.stack([ids[s + 1:s + SEQ_LEN + 1] for s in chunk])).long().to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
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
            "ce_front": float(tot[1] / cnt[1]),
            "ce_mid": float(tot[2] / cnt[2]),
            "ce_back": float(tot[3] / cnt[3])}


def slope(points: list[tuple[int, float]]) -> float | None:
    """log2(데이터) 대 BPC 최소제곱 기울기. 데이터 2배당 BPC 변화량."""
    if len(points) < 2:
        return None
    xs = [math.log2(n) for n, _ in points]
    ys = [b for _, b in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def report(step: int, book: dict[str, dict], elapsed: float) -> dict[str, Any]:
    print(f"\n{'=' * 72}")
    print(f"[CURVE] step {step:,}   경과 {elapsed / 60:.1f}분   (BPC, 낮을수록 좋다)")
    print("=" * 72)
    print("        " + "".join(f"{s}M".rjust(11) for s in SIZES))
    row = "  에폭  "
    for s_ in SIZES:
        ep = book.get(f"{s_}M_w", {}).get("epochs")
        row += (f"{ep:11.2f}" if ep is not None else "          -")
    print(row)
    curves: dict[str, list[tuple[int, float]]] = {}
    for mode in MODES:
        row = f"  {mode}판  "
        pts = []
        for s in SIZES:
            v = book.get(f"{s}M_{mode}", {}).get("bpc")
            row += (f"{v:11.4f}" if v is not None else "          -")
            if v is not None:
                pts.append((s, v))
        curves[mode] = pts
        print(row)
    row = "  차이  "
    for s in SIZES:
        a = book.get(f"{s}M_w", {}).get("bpc")
        b = book.get(f"{s}M_s", {}).get("bpc")
        row += (f"{a - b:+11.4f}" if a is not None and b is not None else "          -")
    print(row)

    out: dict[str, Any] = {"step": step}
    if all(len(curves[m]) >= 2 for m in MODES):
        sw, ss = slope(curves["w"]), slope(curves["s"])
        print()
        print(f"  w판 기울기 {sw:+.4f} BPC / 데이터 2배")
        print(f"  s판 기울기 {ss:+.4f} BPC / 데이터 2배")
        diff = ss - sw
        verdict = ("s 가 더 가파르다 — 흡수력이 바뀌었다" if diff < -0.005
                   else "w 가 더 가파르다" if diff > 0.005
                   else "나란하다 — 이득은 절편일 뿐")
        print(f"  기울기 차이 {diff:+.4f}   {verdict}")
        print(f"  참고: GLIM44 트랜스포머 기울기 -0.196, 글림 -0.088")
        out.update({"slope_w": sw, "slope_s": ss, "slope_diff": diff,
                    "verdict": verdict})
    print("=" * 72 + "\n", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/content/drive/MyDrive/korean_corpus2.txt")
    ap.add_argument("--checkpoint",
                    default="/content/drive/MyDrive/GLIM50/"
                            "glim_50_finite_role_replay_2g_ep1.pt")
    ap.add_argument("--output-dir", default="/content/drive/MyDrive/GLIM106")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[START] GLIM106 device={device} "
          f"{torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    table = payload["model_state"]["glim_emb.struct_table"].float().contiguous()
    chars = payload["vocab_chars"]
    print(f"[CONTRACT] vocab={len(chars) + 1} table={tuple(table.shape)}")

    need = SOURCE_CHARS + VAL_CHARS
    buf, got = [], 0
    with open(args.corpus, encoding="utf-8", errors="ignore") as f:
        while got < need:
            block = f.read(8_000_000)
            if not block:
                break
            buf.append(block)
            got += len(block)
    text = "".join(buf)[:need]
    del buf
    lookup = np.zeros(0x110000, dtype=np.int32)
    for i, ch in enumerate(chars, start=1):
        lookup[ord(ch)] = i
    ids = lookup[np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)]
    del text
    train_ids = ids[:SOURCE_CHARS]
    val_ids = ids[SOURCE_CHARS:]
    print(f"[DATA] train_pool={len(train_ids):,} val={len(val_ids):,} "
          f"oov={(ids == 0).mean():.6%}")

    rng = np.random.default_rng(SEED)
    val_starts = np.linspace(
        0, len(val_ids) - SEQ_LEN - 2, EVAL_WINDOWS, dtype=np.int64)

    tracks: dict[str, dict[str, Any]] = {}
    for size in SIZES:
        limit = size * 1_000_000
        starts = np.arange(0, limit - SEQ_LEN - 1, SEQ_LEN, dtype=np.int64)
        rng.shuffle(starts)
        for mode in MODES:
            key = f"{size}M_{mode}"
            model = build(table, mode, device)
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY,
                                    betas=(0.9, 0.95))
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: min(1.0, (s + 1) / WARMUP))
            hl = -math.log(2.0) / torch.clamp(
                model.blocks[0].tm.w.detach(), max=G.DECAY_W_MAX)
            tracks[key] = {"model": model, "opt": opt, "sched": sched,
                           "starts": starts, "ptr": 0, "size": size,
                           "mode": mode, "skipped": 0}
            print(f"[TRACK] {key:9s} 창 {len(starts):,}  "
                  f"반감기중앙 {float(hl.median()):.2f} "
                  f"5~50대역 {float(((hl >= 5) & (hl <= 50)).float().mean()):.1%}")

    book: dict[str, dict] = {}
    history: list[dict] = []
    t0 = time.time()
    for step in range(1, args.max_steps + 1):
        for key, tr in tracks.items():
            if tr["ptr"] + BATCH_SIZE > len(tr["starts"]):
                rng.shuffle(tr["starts"])
                tr["ptr"] = 0
            sel = tr["starts"][tr["ptr"]:tr["ptr"] + BATCH_SIZE]
            tr["ptr"] += BATCH_SIZE
            x = torch.from_numpy(
                np.stack([train_ids[s:s + SEQ_LEN] for s in sel])).long().to(device)
            y = torch.from_numpy(
                np.stack([train_ids[s + 1:s + SEQ_LEN + 1] for s in sel])).long().to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                logits = tr["model"](x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                   y.reshape(-1), label_smoothing=LABEL_SMOOTH)
            if not torch.isfinite(loss):
                tr["skipped"] += 1
                tr["opt"].zero_grad(set_to_none=True)
                continue
            tr["opt"].zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(tr["model"].parameters(), GRAD_CLIP)
            if not torch.isfinite(gn):
                tr["skipped"] += 1
                tr["opt"].zero_grad(set_to_none=True)
                continue
            tr["opt"].step()
            tr["sched"].step()
            tr["last_loss"] = float(loss.item())
            del logits, loss, x, y

        if step % 50 == 0:
            msg = "  ".join(f"{k}={tracks[k].get('last_loss', float('nan')):.3f}"
                            for k in tracks)
            el = time.time() - t0
            print(f"[TRAIN] step={step:,}/{args.max_steps:,}  {msg}  "
                  f"{step / el:.3f} it/s  eta={(args.max_steps - step) / max(step / el, 1e-9) / 60:.0f}m",
                  flush=True)

        if step % args.eval_every == 0 or step == args.max_steps:
            for key, tr in tracks.items():
                m = evaluate(tr["model"], val_ids, val_starts, device)
                book[key] = {"bpc": m["bpc"], "back_ce": m["ce_back"],
                             "ce": m["ce"], "size_m": tr["size"],
                             "mode": tr["mode"], "skipped": tr["skipped"],
                             "epochs": step * BATCH_SIZE / len(tr["starts"])}
            snap = report(step, book, time.time() - t0)
            history.append({"step": step,
                            "book": {k: dict(v) for k, v in book.items()},
                            **{k: v for k, v in snap.items() if k != "step"}})
            (out / "GLIM106_CURVE.json").write_text(
                json.dumps({"experiment": "GLIM106_CURVE_PARALLEL",
                            "sizes": list(SIZES), "modes": list(MODES),
                            "seq_len": SEQ_LEN, "batch_size": BATCH_SIZE,
                            "lr": LR, "seed": SEED,
                            "latest": book, "history": history},
                           ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[FINAL] {out / 'GLIM106_CURVE.json'}")


if __name__ == "__main__":
    main()
