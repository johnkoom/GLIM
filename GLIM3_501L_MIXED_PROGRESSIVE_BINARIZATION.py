# ============================================================
# GLIM3 501L — 혼합식 progressive 이진화 2×2 (500L 수리판, 로컬)
# ============================================================
# 500L 결과 및 부검 (glim3_500l_seed_anneal_results.json):
#   판정 SEED_ANNEAL_FAIL — D_seed_anneal 5.5611 vs B_cold_hard 4.3093.
#   그러나 부검에서 판정을 무효화하는 병 2개가 나옴:
#     ① τ 기울기 폭발: tanh(x/τ)의 미분은 (1/τ)(1−tanh²). τ=0.03 구간에서
#        bin_grad_norm 405.5 관측 → 하드 전환 직후 trainBPC 9.30으로 붕괴.
#        즉 anneal 스케줄 자체가 병을 유발 (15-13 "테스트가 병 유발" 경고의 재현).
#     ② 하드 구간 불평등: D는 하드 학습 840스텝, B는 2400스텝.
#        D 곡선은 종료 시점에도 하강 중(6.09→5.56)이라 미수렴 상태로 채점됨.
#   → 500L은 "anneal 경로 기각"이 아니라 "이 구현이 실패"로만 읽어야 함.
#
# 501L 수리 (단일 축: 이진화 경로의 기울기·스텝 배분. 모델·데이터·LR 불변):
#   ① 혼합식 progressive 로 교체 (기울기 폭발 원천 제거):
#        q(x) = (1−λ)·hardtanh(x) + λ·sign_STE(x),  λ: 0 → 1
#      미분은 λ와 무관하게 O(1) — τ→0 발산항이 존재하지 않음.
#      (15-11 C분기 법칙 준수: 전 부위 공통 λ 동시 점증, 부위 스태거 금지)
#   ② 하드 구간 평등화: 총 3600스텝 고정. 혼합 트랙은 앞 1200만 λ 상승,
#      뒤 2400은 완전 하드. 하드 트랙은 3600 전부 하드.
#      → 최종끼리 = 동일 총예산 비교 / B·E의 step2400 커브값 vs C·D 최종
#        = 동일 하드스텝 비교. 두 잣대 모두 기록해 어느 쪽으로도 못 숨게 함.
#
# 판정 (사전 등록, 점수 개봉 전 확정 — 500L 판정선 승계):
#   주 판정은 동일 총예산 최종 BPC 기준.
#   SEED_MIX_PASS  : D < B − 0.05   → 경로 유죄 확정 (400번대 90판은 도달경로 탓)
#   PATH_NEUTRAL   : |D − B| ≤ 0.05 → 경로 무죄 → 이진 몸통 구조 재판 개시
#   SEED_MIX_FAIL  : D > B + 0.05   → seed+혼합 경로도 하드 콜드스타트만 못함
#   건강 게이트(15-13 게이트1): 혼합 구간 bin_grad_norm 이 하드 구간의 20배를
#     넘으면 GRADIENT_BLOWUP 으로 기록 (500L 재발 감시. 판정과 별도 병기).
#
# 한계 (승계): 로컬 500K자 소규모. 절대 BPC는 콜랩 본선과 비교 불가,
#   트랙 간 상대비교만 유효. 존재검증이지 성능 주장 아님.
# ============================================================

import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from GLIM3_500L_SEED_ANNEAL_BINARIZATION import (
    BASE,
    CKPT_PATH,
    SEED,
    SEQ_LEN,
    BATCH,
    LR,
    GRAD_CLIP,
    GLIM500Model,
    BinLinear,
    SignSTE,
    load_data,
    batches,
    evaluate,
    DEVICE,
)
import GLIM3_500L_SEED_ANNEAL_BINARIZATION as L500

RESULTS_PATH = os.path.join(BASE, "glim3_501l_mixed_progressive_results.json")

TOTAL_STEPS = 3600
MIX_STEPS = 1200          # 앞 1/3 만 λ 상승, 뒤 2400 = 하드 (B/E 의 2400 커브와 동일 하드량)
HARD_REF_STEP = 2400      # 동일 하드스텝 비교용 커브 지점
VAL_EVERY = 400


def lam_at(step: int, mixed: bool) -> float:
    """혼합 계수. mixed=False 면 항상 1.0 (처음부터 하드)."""
    if not mixed:
        return 1.0
    if step >= MIX_STEPS:
        return 1.0
    return step / MIX_STEPS


def mixed_quantize(x: torch.Tensor, lam: float, scale: torch.Tensor | None = None):
    """원본과 이진화의 혼합: (1−λ)·x + λ·(sign_STE(x)·α).

    ★ λ=0 에서 정확히 항등 (원본 그대로) 이어야 seed 이식이 보존된다.
      500L 은 tanh(x/τ)·α 였다 — τ=1 에서도 값이 α(≈0.02)배로 축소돼
      **출발점부터 60G 가중치가 파괴된 상태**였음. 스모크에서 적발
      (λ=0 인데 trainBPC 11.37). 500L 의 SEED_ANNEAL_FAIL 은 이 버그를
      함께 채점한 결과이므로 seed 이식의 판정으로 인용 불가.
    기울기는 λ 무관 O(1) — 500L 의 1/τ 폭발도 동시에 제거된다.
    """
    q = SignSTE.apply(x)
    if scale is not None:
        q = q * scale
    if lam >= 1.0:
        return q
    return (1.0 - lam) * x + lam * q


def patched_forward(self: BinLinear, x: torch.Tensor) -> torch.Tensor:
    if not self.binary_on:
        return F.linear(x, self.weight, self.bias)
    alpha = self.weight.abs().mean(dim=1, keepdim=True).detach()
    w = mixed_quantize(self.weight, self.tau, alpha)   # self.tau 를 λ 로 재사용
    if self.binarize_act:
        x = mixed_quantize(x, self.tau)                # 활성은 α 없음
    return F.linear(x, w, self.bias)


BinLinear.forward = patched_forward   # 혼합식으로 교체 (500L 의 tanh(x/τ) 폐기)


def build(track: str, ck, struct_table, vocab_size: int) -> nn.Module:
    """★ 501L 자체 build. L500.build 는 트랙 이름을 하드코딩해서 501L 의
    'D_seed_mix' 를 seed 대상으로 인식하지 못한다 (스모크에서 적발:
    seed 트랙인데 λ=0 valBPC 11.99 = 랜덤 초기화 값). 여기선 이름에
    'seed' 또는 'float60G' 가 있으면 로드하고, 로드 수를 반드시 출력한다."""
    binarize = track != "A_float60G"
    model = GLIM500Model(struct_table, binarize).to(DEVICE)
    if ("seed" in track) or (track == "A_float60G"):
        src = ck["model_state"]
        tgt = model.state_dict()
        loaded = 0
        for k, v in src.items():
            if k in tgt and tgt[k].shape == v.shape:
                tgt[k] = v.clone()
                loaded += 1
        model.load_state_dict(tgt)
        assert loaded == len(src), f"seed 로드 불완전: {loaded}/{len(src)}"
        print(f"    [seed] loaded {loaded}/{len(src)}")
    return model


def run_track(track: str, ck, struct_table, train_ids, val_ids, vocab_size: int) -> dict:
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = build(track, ck, struct_table, vocab_size)

    if track == "A_float60G":
        bpc = evaluate(model, val_ids)
        return {"track": track, "final_bpc": bpc, "curve": [[0, bpc]], "steps": 0,
                "note": "no training, float anchor"}

    mixed = track in ("C_cold_mix", "D_seed_mix")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    curve, health = [], []
    mix_gnorm, hard_gnorm = [], []
    model.train()
    t0 = time.time()
    for step in range(TOTAL_STEPS):
        lam = lam_at(step, mixed)
        model.set_tau(lam)
        x, y = batches(train_ids, SEQ_LEN, BATCH, gen)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step % 200 == 0:
            st = model.binary_stats()
            st.update({"step": step, "lam": lam, "train_bpc": float(loss) / math.log(2)})
            health.append(st)
            (mix_gnorm if lam < 1.0 else hard_gnorm).append(st["bin_grad_norm"])
            print(f"    step {step:5d} lam {lam:.3f} "
                  f"trainBPC {st['train_bpc']:.4f} gnorm {st['bin_grad_norm']:.3f}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        if (step + 1) % VAL_EVERY == 0:
            model.set_tau(1.0)          # 평가는 항상 완전 하드 이진
            b = evaluate(model, val_ids)
            curve.append([step + 1, b])
            print(f"    step {step+1:5d}  valBPC(hard) {b:.4f}")
    model.set_tau(1.0)
    final = evaluate(model, val_ids)
    at_ref = next((v for s, v in curve if s == HARD_REF_STEP), None)
    blowup = bool(mix_gnorm and hard_gnorm
                  and max(mix_gnorm) > 20.0 * (sum(hard_gnorm) / len(hard_gnorm)))
    return {"track": track, "final_bpc": final, "bpc_at_2400": at_ref, "curve": curve,
            "health": health, "steps": TOTAL_STEPS, "gradient_blowup": blowup,
            "minutes": round((time.time() - t0) / 60, 2)}


def main() -> None:
    print(f"device={DEVICE}")
    ck, struct_table, train_ids, val_ids, oov, vocab_size = load_data()
    print(f"train={train_ids.numel():,}자 val={val_ids.numel():,}자 vocab={vocab_size}")

    tracks = ["A_float60G", "B_cold_hard", "C_cold_mix", "E_seed_hard", "D_seed_mix"]
    results = {}
    for t in tracks:
        print(f"\n=== {t} ===")
        results[t] = run_track(t, ck, struct_table, train_ids, val_ids, vocab_size)

    A = results["A_float60G"]["final_bpc"]
    B = results["B_cold_hard"]["final_bpc"]
    C = results["C_cold_mix"]["final_bpc"]
    D = results["D_seed_mix"]["final_bpc"]
    E = results["E_seed_hard"]["final_bpc"]

    if D < B - 0.05:
        verdict = "SEED_MIX_PASS"
    elif D > B + 0.05:
        verdict = "SEED_MIX_FAIL"
    else:
        verdict = "PATH_NEUTRAL"

    summary = {
        "verdict": verdict,
        "bpc_equal_budget": {"A_float60G": A, "B_cold_hard": B, "C_cold_mix": C,
                             "E_seed_hard": E, "D_seed_mix": D},
        "bpc_equal_hard_steps": {
            "B_cold_hard@2400": results["B_cold_hard"]["bpc_at_2400"],
            "E_seed_hard@2400": results["E_seed_hard"]["bpc_at_2400"],
            "C_cold_mix_final": C, "D_seed_mix_final": D},
        "delta_vs_cold_hard": {"total_D": B - D, "mix_only_C": B - C,
                               "seed_only_E": B - E,
                               "interaction": (B - D) - (B - C) - (B - E)},
        "binarization_tax_best_vs_float": min(B, C, D, E) - A,
        "gradient_blowup": {t: results[t].get("gradient_blowup")
                            for t in tracks if t != "A_float60G"},
        "config": {"steps": TOTAL_STEPS, "mix_steps": MIX_STEPS,
                   "hard_fraction": round(1 - MIX_STEPS / TOTAL_STEPS, 3),
                   "seq": SEQ_LEN, "batch": BATCH, "lr": LR, "seed": SEED},
        "repairs_vs_500L": ["tanh(x/tau) → 혼합식 (기울기 O(1))",
                            "하드 구간 840 → 2400 스텝 (B/E 와 동일)"],
        "limits": "로컬 500K자 소규모 — 트랙 간 상대비교만 유효",
    }
    results["_summary"] = summary
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 56)
    print(f"verdict: {verdict}")
    for k, v in summary["bpc_equal_budget"].items():
        print(f"  {k:16s} {v:.4f}")
    d = summary["delta_vs_cold_hard"]
    print(f"  total D-vs-B   {d['total_D']:+.4f}")
    print(f"  mix only  (C)  {d['mix_only_C']:+.4f}")
    print(f"  seed only (E)  {d['seed_only_E']:+.4f}")
    print(f"  interaction    {d['interaction']:+.4f}")
    print(f"  blowup         {summary['gradient_blowup']}")
    print(f"-> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
