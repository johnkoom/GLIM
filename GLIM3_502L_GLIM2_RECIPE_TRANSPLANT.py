# ============================================================
# GLIM3 502L — 글림2-04 이진화 레시피 이식 (로컬)
# ============================================================
# 배경:
#   500L(SEED_ANNEAL_FAIL) / 501L(SEED_MIX_FAIL) 에서 모든 이진 트랙이
#   4.33~4.58 밴드에 수렴. 초기화(랜덤/60G seed)·경로(하드/점진) 무관.
#   → "이진 몸통의 천장"으로 읽었으나, 부팅팩 15-3d 대조에서 이상 발견:
#     GLIM2-04 콜랩 실측 sandwich(활성+전가중치) 세금은 **+0.416** (PPL 9.81,
#     "XNOR 기계 v0 성립"). 우리 로컬 세금은 **+1.89** — 4.5배.
#   → 천장이 아니라 **이미 성립한 레시피를 안 쓴 구현 문제** 가설.
#
# GLIM2_04_COLAB.py 대조로 확인된 501L 의 위반 3건:
#   ① sign 지점: 글림2는 LN 출력 직후에만 (ln1/ln2 를 BinAct 로 래핑).
#      LN 이 평균 0 근처로 정규화한 신호라야 sign 이 방향을 보존한다.
#      501L 은 W_r/W_k/W_v/W_o 각 입력마다 sign — mu 믹싱으로 평균 0 이
#      깨진 신호라 정보 손실.
#   ② 활성 α: 글림2는 α = 토큰별 |x| 평균(detach) 을 곱해 크기를 복원.
#      501L 은 맨 sign — 크기 정보를 통째로 버림.
#   ③ tm key: 501L 은 k 도 이진 활성 경로를 타 exp(w+k) 로 들어감 →
#      재귀 심장이 극단화. 글림2는 활성 이진화를 LN 뒤로 한정해 k 는 float.
#   (+ GELU 출력 뒤 sign 금지 — 비음수 편향이라 sign 시 정보 전멸. 글림2 주석 line 11)
#
# 이 실험 = 위 3건을 글림2-04 원본 그대로 이식한 단일 변수 판.
#   모델·데이터·스텝·LR·시드 전부 501L 과 동일. 바뀌는 것은 이진화 방식뿐.
#
# 트랙:
#   A_float60G   : 학습 0, float 앵커 (2.4411 재확인)
#   B501_cold_hard : 501L 방식 이진화 (재현 대조군, 4.3569 앵커)
#   F_recipe_cold  : 글림2 레시피 + 랜덤 초기화
#   G_recipe_seed  : 글림2 레시피 + 60G seed
#     (seed 축을 다시 넣는 이유: 501L 에서 seed 가 무효였던 것이 seed 자체
#      때문인지, 파괴된 이진화 위에서 재본 탓인지 아직 안 갈렸음.
#      레시피가 정상화되면 seed 효과도 다시 측정되어야 한다.)
#
# 사전 등록 판정 (점수 개봉 전 확정):
#   RECIPE_PASS    : min(F,G) < 3.00        (세금 ≤ 0.56 — 글림2 +0.416 권역)
#   PARTIAL_GAIN   : 3.00 ≤ min(F,G) < 4.28 (501L 최선 4.3348 을 0.05 이상 개선)
#   RECIPE_NULL    : min(F,G) ≥ 4.28        (레시피 이식 무효 → 데이터 규모 가설로)
#   부차: G−F = 정상 이진화 위에서의 seed 효과 (501L 의 seed 판정 재심).
#
# 한계 (승계): 로컬 450K자. 글림2-04 는 400M자 — 세금 절대값 직접 비교 불가.
#   본 실험이 재는 것은 "같은 로컬 조건에서 레시피 교체가 세금을 줄이는가".
# ============================================================

import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from GLIM3_500L_SEED_ANNEAL_BINARIZATION import (
    BASE, SEED, SEQ_LEN, BATCH, LR, GRAD_CLIP, HIDDEN, DROPOUT, SCAN_CHUNK,
    N_LAYERS, STRUCT_DIM, DECAY_W_MAX, GLIMLookupProjection, RWKVTimeMixing,
    load_data, batches, evaluate, DEVICE,
)

RESULTS_PATH = os.path.join(BASE, "glim3_502l_recipe_transplant_results.json")

TOTAL_STEPS = 3600
VAL_EVERY = 400


# ============================================================
# 글림2-04 원본 이진화 프리미티브 (GLIM2_04_COLAB.py:1296-1321 그대로)
# ============================================================
class BinLinear(nn.Linear):
    """XNOR-Net식 가중치 이진화. W_b = α·sign(W), α = 행별 |W| 평균(detach).
    backward 는 STE 로 latent float W 에 identity. bias·활성은 float."""

    def forward(self, x):
        w = self.weight
        alpha = w.abs().mean(dim=1, keepdim=True).detach()
        w_b = alpha * torch.sign(w)
        w_b = torch.where(w_b == 0, alpha, w_b)
        w_ste = (w_b - w).detach() + w
        return F.linear(x, w_ste, self.bias)


class BinAct(nn.Module):
    """활성 이진화. α·sign(x), α = 토큰별 |x| 평균(detach).
    STE 는 clipped 표준형 (|x|≤1 만 통과). **LN 출력 뒤에만** 배치."""

    def forward(self, x):
        alpha = x.abs().mean(dim=-1, keepdim=True).detach()
        s_ = torch.sign(x)
        s_ = torch.where(s_ == 0, torch.ones_like(s_), s_)
        xc = torch.clamp(x, -1.0, 1.0)
        return alpha * ((s_ - xc).detach() + xc)


# ============================================================
# 모델 — 501L 과 같은 골격, 이진화만 레시피 방식
# ============================================================
class RecipeBlock(nn.Module):
    """글림2-04 배치: LN 직후 BinAct, Linear 는 BinLinear(가중치만).
    cm 의 두 번째 Linear 는 GELU 출력을 받으므로 활성 이진화 없음."""

    def __init__(self, dim, dropout, scan_chunk, binarize):
        super().__init__()
        ln1, ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ln1 = nn.Sequential(ln1, BinAct()) if binarize else ln1
        self.ln2 = nn.Sequential(ln2, BinAct()) if binarize else ln2
        self.tm = RWKVTimeMixing(dim, scan_chunk, binarize=False)  # 활성 이진 안 함
        if binarize:   # tm 의 W_* 는 가중치만 이진으로 교체
            for name in ("W_r", "W_k", "W_v", "W_o"):
                old = getattr(self.tm, name)
                new = BinLinear(dim, dim, bias=False)
                new.weight.data.copy_(old.weight.data)
                setattr(self.tm, name, new)
        lin1 = BinLinear(dim, dim * 4) if binarize else nn.Linear(dim, dim * 4)
        lin2 = BinLinear(dim * 4, dim) if binarize else nn.Linear(dim * 4, dim)
        self.cm = nn.Sequential(lin1, nn.GELU(), nn.Dropout(dropout), lin2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.tm(self.ln1(x)))
        x = x + self.drop(self.cm(self.ln2(x)))
        return x


class GLIM502Model(nn.Module):
    def __init__(self, struct_table, binarize):
        super().__init__()
        vocab_size = int(struct_table.shape[0])
        self.glim_emb = GLIMLookupProjection(struct_table)
        self.blocks = nn.ModuleList(
            [RecipeBlock(HIDDEN, DROPOUT, SCAN_CHUNK, binarize) for _ in range(N_LAYERS)]
        )
        self.head = nn.Linear(HIDDEN, vocab_size)
        self.role_selector = nn.Linear(HIDDEN, 1)

    def forward(self, char_ids):
        h = self.glim_emb(char_ids)
        for b in self.blocks:
            h = b(h)
        return self.head(h)


def remap_seed_state(src: dict) -> dict:
    """60G ckpt 키 → RecipeBlock 키. 이진화 시 ln1/ln2 가 Sequential 로
    한 겹 들어가므로 'blocks.N.ln1.weight' → 'blocks.N.ln1.0.weight'."""
    out = {}
    for k, v in src.items():
        nk = k
        for ln in ("ln1", "ln2"):
            nk = nk.replace(f".{ln}.weight", f".{ln}.0.weight")
            nk = nk.replace(f".{ln}.bias", f".{ln}.0.bias")
        out[nk] = v
    return out


def build(track, ck, struct_table):
    binarize = track != "A_float60G"
    model = GLIM502Model(struct_table, binarize).to(DEVICE)
    if ("seed" in track) or (track == "A_float60G"):
        src = ck["model_state"]
        src = remap_seed_state(src) if binarize else dict(src)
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


def run_track(track, ck, struct_table, train_ids, val_ids):
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = build(track, ck, struct_table)
    if track == "A_float60G":
        b = evaluate(model, val_ids)
        return {"track": track, "final_bpc": b, "curve": [[0, b]], "steps": 0}

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    curve = []
    model.train()
    t0 = time.time()
    for step in range(TOTAL_STEPS):
        x, y = batches(train_ids, SEQ_LEN, BATCH, gen)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step % 400 == 0:
            print(f"    step {step:5d} trainBPC {float(loss)/math.log(2):.4f}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        if (step + 1) % VAL_EVERY == 0:
            b = evaluate(model, val_ids)
            curve.append([step + 1, b])
            print(f"    step {step+1:5d}  valBPC {b:.4f}")
    final = evaluate(model, val_ids)
    return {"track": track, "final_bpc": final, "curve": curve,
            "steps": TOTAL_STEPS, "minutes": round((time.time() - t0) / 60, 2)}


def main():
    ck, struct_table, train_ids, val_ids, oov, vocab_size = load_data()
    print(f"train={train_ids.numel():,}자 val={val_ids.numel():,}자")

    tracks = ["A_float60G", "F_recipe_cold", "G_recipe_seed"]
    results = {}
    for t in tracks:
        print(f"\n=== {t} ===")
        results[t] = run_track(t, ck, struct_table, train_ids, val_ids)

    A = results["A_float60G"]["final_bpc"]
    Fc = results["F_recipe_cold"]["final_bpc"]
    G = results["G_recipe_seed"]["final_bpc"]
    best = min(Fc, G)
    PRIOR_501L_BEST = 4.3348   # C_cold_mix

    if best < 3.00:
        verdict = "RECIPE_PASS"
    elif best < PRIOR_501L_BEST - 0.05:
        verdict = "PARTIAL_GAIN"
    else:
        verdict = "RECIPE_NULL"

    summary = {
        "verdict": verdict,
        "bpc": {"A_float60G": A, "F_recipe_cold": Fc, "G_recipe_seed": G},
        "binarization_tax": {"recipe_best": best - A,
                             "prior_501L": PRIOR_501L_BEST - A},
        "tax_reduction_vs_501L": (PRIOR_501L_BEST - A) - (best - A),
        "seed_effect_G_minus_F": G - Fc,
        "reference": {"glim2_04_colab_sandwich_tax": 0.416,
                      "prior_501L_best_bpc": PRIOR_501L_BEST},
        "config": {"steps": TOTAL_STEPS, "seq": SEQ_LEN, "batch": BATCH,
                   "lr": LR, "seed": SEED},
        "limits": "로컬 450K자 — 글림2-04(400M자)와 세금 절대값 직접 비교 불가",
    }
    results["_summary"] = summary
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 56)
    print(f"verdict: {verdict}")
    for k, v in summary["bpc"].items():
        print(f"  {k:16s} {v:.4f}")
    print(f"  recipe tax     {best - A:+.4f}   (501L {PRIOR_501L_BEST - A:+.4f})")
    print(f"  tax reduction  {summary['tax_reduction_vs_501L']:+.4f}")
    print(f"  seed effect    {G - Fc:+.4f}")
    print(f"-> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
