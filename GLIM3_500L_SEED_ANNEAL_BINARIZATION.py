# ============================================================
# GLIM3 500L — 60G seed × τ-anneal 이진화 2×2 (로컬 RTX 3060 Ti)
# ============================================================
# 배경 (2026-08-12 진단):
#   GLIM3 400~497 (Q3/XNOR 계열 90여 판)이 전부 QUALITY_FAIL_CLOSE 또는
#   NO_SCORE_STOP. 공통점 = 이진 몸통을 "하드 이진 콜드스타트"로 세우려 함.
#   494P 부검 소견: 숨은상태 팔 부호변화 0% = 구조가 애초에 깨어나지 않음.
#   부팅팩 15-11/15-12 법칙: "이진 평형은 존재하나 텔레포트 불가, anneal로만 도달."
#   그런데 400번대에 float→이진 anneal 일정 0건, 60G seed 로딩 0건 (오빠 감사 확정).
#
# 이 실험이 묻는 것:
#   90판이 죽은 게 (a) 이진 몸통 자체의 한계인가, (b) 도달 경로(콜드스타트)의 문제인가.
#
# 설계 = 2×2 완전 요인 (단일변수 귀속 가능):
#             하드 이진 콜드스타트        τ-anneal
#   랜덤 초기화   B: cold_hard (400번대 재현)  C: cold_anneal
#   60G seed      E: seed_hard                D: seed_anneal  ★ 안 태운 카드
#   + A: float60G_eval (학습 0, 상한 앵커)
#   → D−B = 총 효과 / C−B = anneal 단독 / E−B = seed 단독 / 초가산 = D−C−E+B
#
# 이진화 범위 (부팅팩 15-3d GLIM2-04 sandwich 정의 승계):
#   blocks[*].tm.W_{r,k,v,o} + blocks[*].cm.{0,3} 가중치 이진 + 층간 활성 이진.
#   재귀 심장(decay w, state 누적)은 float 사수. glim_emb/head도 float
#   (15-3d: head는 입력이 GELU/잔차라 float, 여기선 몸통 이진화가 쟁점).
#
# τ 스케줄 (15-13 스모크 규약: 절대 스텝 정의 의무):
#   tanh(x/τ), τ 1.0 → 0.02, ANNEAL_STEPS 동안 지수 감쇠, 이후 하드 sign.
#   하드 구간 ≥30% 보장 (HARD_STEPS/TOTAL_STEPS = 0.35).
#   전 부위 동시 (15-11 C분기 법칙: 부위 스태거 금지).
#
# 판정 (사전 등록, 점수 개봉 전 확정):
#   주 판정 = val BPC (동일 스텝/배치/LR/시드, 공통 val).
#   SEED_ANNEAL_PASS : D < B − 0.05  (경로 유죄 확정 = 90판은 경로 탓)
#   PATH_NEUTRAL     : |D − B| ≤ 0.05 (경로 무죄 → 이진 몸통 구조 재판 개시)
#   SEED_ANNEAL_FAIL : D > B + 0.05  (seed 이식이 오히려 해로움)
#   부차: C/E로 anneal·seed 각각의 기여 분해. float 앵커 A와의 격차 = 이진화 세금.
#
# 한계 명시 (결과 해석 시 필수):
#   로컬 코퍼스 캐시 500K자 = 소규모. 절대 BPC는 콜랩 본선(2.6~3.4)과 비교 불가.
#   트랙 간 상대 비교만 유효. 이건 존재검증(경로가 사는가)이지 성능 주장이 아님.
# ============================================================

import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH = os.path.join(BASE, "glim_60_role_lane_only.pt")
CACHE_PATH = os.path.join(BASE, "glim3_00_local_corpus_cache.npz")
RESULTS_PATH = os.path.join(BASE, "glim3_500l_seed_anneal_results.json")

# --- 60G 체크포인트와 동일 불변량 (변경 금지) ---
STRUCT_DIM = 58
HIDDEN = 512
N_LAYERS = 6
DROPOUT = 0.1
SCAN_CHUNK = 96   # 60G는 8. 청크 분할은 스캔 재결합일 뿐이라 수학적 등가 —
                  # 실측 확인: chunk 8/48/96 모두 float 앵커 evalBPC 2.4411 동일, 속도 5배.
DECAY_W_MAX = -0.001
UNK_ID = 0

# --- 학습 예산 (전 트랙 동일) ---
SEQ_LEN = 192
BATCH = 12
TOTAL_STEPS = 2400
ANNEAL_STEPS = 1560          # 65% — 나머지 35%는 하드 구간 (≥30% 규약 충족)
TAU_START, TAU_END = 1.0, 0.02
LR = 3e-4
GRAD_CLIP = 1.0
VAL_EVERY = 400
SEED = 1234
VAL_CHARS = 50_000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = False   # STE 부호 경계가 bf16에서 뭉개지는 걸 피함 (grad 기아 오진 방지)


def autocast_ctx():
    return nullcontext()


# ============================================================
# 이진화 프리미티브 — τ-anneal STE
# ============================================================
class SignSTE(torch.autograd.Function):
    """하드 sign + straight-through (하드 구간 전용)."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.sign(x + 1e-12)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * (x.abs() <= 1.0).to(g.dtype)   # hardtanh 창


def quantize(x: torch.Tensor, tau: float) -> torch.Tensor:
    """tau > 0 이면 tanh(x/tau) 연화, tau <= 0 이면 하드 sign STE."""
    if tau <= 0.0:
        return SignSTE.apply(x)
    return torch.tanh(x / tau)


class BinLinear(nn.Module):
    """가중치 이진 + (선택) 입력 활성 이진. α = 행별 평균절대값 스케일."""

    def __init__(self, in_f: int, out_f: int, bias: bool, binarize_act: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, std=0.02)
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        self.binarize_act = binarize_act
        self.tau = 1.0          # 러너가 매 스텝 갱신
        self.binary_on = True   # float 앵커 트랙에선 False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.binary_on:
            return F.linear(x, self.weight, self.bias)
        alpha = self.weight.abs().mean(dim=1, keepdim=True).detach()
        w = quantize(self.weight, self.tau) * alpha
        if self.binarize_act:
            x = quantize(x, self.tau)
        return F.linear(x, w, self.bias)


# ============================================================
# 60G 아키텍처 복제 (키 이름까지 동일 — ckpt 직접 로드 가능)
# ============================================================
class GLIMFeatureProjection(nn.Module):
    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STRUCT_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames)


class GLIMLookupProjection(GLIMFeatureProjection):
    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__(HIDDEN, DROPOUT)
        self.register_buffer("struct_table", struct_table.detach().clone().float())

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        return super().forward(self.struct_table[char_ids])


class RWKVTimeMixing(nn.Module):
    """GLIM60과 키 이름 동일. W_* 만 BinLinear 로 교체 (bias 없음 동일)."""

    def __init__(self, dim: int, scan_chunk: int, binarize: bool) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        mk = (lambda: BinLinear(dim, dim, False, True)) if binarize else (
            lambda: nn.Linear(dim, dim, bias=False)
        )
        self.W_r, self.W_k, self.W_v, self.W_o = mk(), mk(), mk(), mk()
        self.w = nn.Parameter(torch.ones(dim) * -0.5)
        self.chunk_size = max(1, int(scan_chunk))
        self.decay_w_max = float(DECAY_W_MAX)

    @staticmethod
    def _parallel_decay_scan(state, updates, decay):
        _, chunk_length, dim = updates.shape
        if chunk_length == 0:
            return updates, state
        steps = torch.arange(chunk_length, device=updates.device, dtype=updates.dtype)
        decay_view = decay.view(1, 1, dim)
        step_delta = steps.view(chunk_length, 1) - steps.view(1, chunk_length) - 1
        valid = (step_delta >= 0).unsqueeze(-1)
        local_kernel = torch.pow(
            decay_view, step_delta.clamp_min(0).to(updates.dtype).unsqueeze(-1)
        )
        local_kernel = torch.where(valid, local_kernel, torch.zeros_like(local_kernel))
        local_previous = torch.einsum("bid,jid->bjd", updates, local_kernel)
        state_scale = torch.pow(decay_view, steps.view(1, chunk_length, 1))
        state_before = state.unsqueeze(1) * state_scale + local_previous
        tail_scale = torch.pow(
            decay_view, (chunk_length - 1 - steps).view(1, chunk_length, 1)
        )
        state_end = state * torch.pow(decay, chunk_length).view(1, dim) + torch.sum(
            updates * tail_scale, dim=1
        )
        return state_before, state_end

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        mix_r = torch.sigmoid(self.mu_r)
        mix_k = torch.sigmoid(self.mu_k)
        mix_v = torch.sigmoid(self.mu_v)
        receptance = torch.sigmoid(self.W_r(mix_r * x + (1.0 - mix_r) * previous))
        key = self.W_k(mix_k * x + (1.0 - mix_k) * previous)
        value = self.W_v(mix_v * x + (1.0 - mix_v) * previous)
        work_dtype = x.dtype
        # 재귀 심장 = float 사수 (이진화 대상 아님)
        decay = torch.exp(torch.clamp(self.w, max=self.decay_w_max)).to(work_dtype)
        weight = torch.exp(
            torch.clamp(self.w.view(1, 1, dim) + key, max=30.0)
        )
        weighted_value = weight * value
        numerator = torch.zeros(batch, dim, device=x.device, dtype=work_dtype)
        denominator = torch.zeros(batch, dim, device=x.device, dtype=work_dtype)
        output = torch.empty(batch, length, dim, device=x.device, dtype=work_dtype)
        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            value_chunk = weighted_value[:, start:end]
            weight_chunk = weight[:, start:end]
            numerator_before, numerator = self._parallel_decay_scan(
                numerator, value_chunk, decay
            )
            denominator_before, denominator = self._parallel_decay_scan(
                denominator, weight_chunk, decay
            )
            output[:, start:end] = (numerator_before + value_chunk) / (
                denominator_before + weight_chunk + 1.0e-8
            )
        return self.W_o(receptance * output)


class RWKVBlock(nn.Module):
    def __init__(self, dim: int, dropout: float, scan_chunk: int, binarize: bool) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim, scan_chunk, binarize)
        if binarize:
            self.cm = nn.Sequential(
                BinLinear(dim, dim * 4, True, True),
                nn.GELU(),
                nn.Dropout(dropout),
                BinLinear(dim * 4, dim, True, False),  # GELU 출력은 비대칭 → 활성 float
            )
        else:
            self.cm = nn.Sequential(
                nn.Linear(dim, dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim * 4, dim),
            )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.tm(self.ln1(x)))
        x = x + self.drop(self.cm(self.ln2(x)))
        return x


class GLIM500Model(nn.Module):
    def __init__(self, struct_table: torch.Tensor, binarize: bool) -> None:
        super().__init__()
        vocab_size = int(struct_table.shape[0])
        self.glim_emb = GLIMLookupProjection(struct_table)
        self.blocks = nn.ModuleList(
            [RWKVBlock(HIDDEN, DROPOUT, SCAN_CHUNK, binarize) for _ in range(N_LAYERS)]
        )
        self.head = nn.Linear(HIDDEN, vocab_size)
        self.role_selector = nn.Linear(HIDDEN, 1)   # ckpt 키 호환용 (미사용)

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.glim_emb(char_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return self.head(hidden)

    def set_tau(self, tau: float) -> None:
        for m in self.modules():
            if isinstance(m, BinLinear):
                m.tau = tau

    def binary_stats(self) -> dict:
        """건강 지표 (15-13 게이트1): 가중치 부호 여유·grad 크기."""
        gnorm, wabs, n = 0.0, 0.0, 0
        for m in self.modules():
            if isinstance(m, BinLinear):
                if m.weight.grad is not None:
                    gnorm += float(m.weight.grad.norm())
                wabs += float(m.weight.abs().mean())
                n += 1
        return {"bin_grad_norm": gnorm, "bin_w_absmean": wabs / max(n, 1), "bin_layers": n}


# ============================================================
# 데이터 — 로컬 캐시를 60G vocab 으로 재인코딩
# ============================================================
def load_data():
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    vocab_chars = ck["vocab_chars"]
    struct_table = ck["model_state"]["glim_emb.struct_table"].float()
    char_to_id = {c: i + 1 for i, c in enumerate(vocab_chars)}   # 0 = UNK

    z = np.load(CACHE_PATH, allow_pickle=True)
    ids_src = z["ids"].astype(np.int64)
    id_to_char = z["id_to_char"]
    text = "".join(str(id_to_char[i]) for i in ids_src)

    ids = np.fromiter((char_to_id.get(c, UNK_ID) for c in text), dtype=np.int64,
                      count=len(text))
    oov = float((ids == UNK_ID).mean())
    train_ids = torch.from_numpy(ids[:-VAL_CHARS])
    val_ids = torch.from_numpy(ids[-VAL_CHARS:])
    return ck, struct_table, train_ids, val_ids, oov, len(vocab_chars) + 1


def batches(ids: torch.Tensor, seq: int, batch: int, gen: torch.Generator):
    hi = ids.numel() - seq - 1
    idx = torch.randint(0, hi, (batch,), generator=gen)
    x = torch.stack([ids[i : i + seq] for i in idx])
    y = torch.stack([ids[i + 1 : i + seq + 1] for i in idx])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def evaluate(model: nn.Module, val_ids: torch.Tensor) -> float:
    model.eval()
    total_nll, total_n = 0.0, 0
    seq = SEQ_LEN
    for start in range(0, val_ids.numel() - seq - 1, seq * 4):
        x = val_ids[start : start + seq].unsqueeze(0).to(DEVICE)
        y = val_ids[start + 1 : start + seq + 1].unsqueeze(0).to(DEVICE)
        logits = model(x)
        nll = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1),
                              reduction="sum")
        total_nll += float(nll)
        total_n += y.numel()
    model.train()
    return total_nll / max(total_n, 1) / math.log(2.0)   # BPC


def tau_at(step: int) -> float:
    """절대 스텝 정의 (15-13). ANNEAL_STEPS 이후 하드 sign(-1 반환)."""
    if step >= ANNEAL_STEPS:
        return -1.0
    r = step / max(ANNEAL_STEPS, 1)
    return TAU_START * ((TAU_END / TAU_START) ** r)


def build(track: str, ck, struct_table, vocab_size: int) -> nn.Module:
    binarize = track != "A_float60G"
    model = GLIM500Model(struct_table, binarize).to(DEVICE)
    if track in ("A_float60G", "D_seed_anneal", "E_seed_hard"):
        src = ck["model_state"]
        tgt = model.state_dict()
        loaded, skipped = 0, 0
        for k, v in src.items():
            if k in tgt and tgt[k].shape == v.shape:
                tgt[k] = v.clone()
                loaded += 1
            else:
                skipped += 1
        model.load_state_dict(tgt)
        print(f"    [seed] loaded {loaded} / skipped {skipped}")
    return model


def run_track(track: str, ck, struct_table, train_ids, val_ids, vocab_size: int) -> dict:
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = build(track, ck, struct_table, vocab_size)

    if track == "A_float60G":   # 학습 0, 앵커
        bpc = evaluate(model, val_ids)
        return {"track": track, "final_bpc": bpc, "curve": [[0, bpc]], "steps": 0,
                "note": "no training, float anchor"}

    use_anneal = track in ("C_cold_anneal", "D_seed_anneal")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    curve, health = [], []
    model.train()
    t0 = time.time()
    for step in range(TOTAL_STEPS):
        tau = tau_at(step) if use_anneal else -1.0   # 하드 트랙은 처음부터 sign
        model.set_tau(tau)
        x, y = batches(train_ids, SEQ_LEN, BATCH, gen)
        with autocast_ctx():
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step % 200 == 0:
            st = model.binary_stats()
            st.update({"step": step, "tau": tau, "train_bpc": float(loss) / math.log(2)})
            health.append(st)
            print(f"    step {step:5d} tau {tau:+.4f} "
                  f"trainBPC {st['train_bpc']:.4f} gnorm {st['bin_grad_norm']:.3f}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        if (step + 1) % VAL_EVERY == 0:
            model.set_tau(-1.0)   # 평가는 항상 하드 이진 (배포 조건 동일)
            b = evaluate(model, val_ids)
            curve.append([step + 1, b])
            print(f"    step {step+1:5d}  valBPC(hard) {b:.4f}")
    model.set_tau(-1.0)
    final = evaluate(model, val_ids)
    return {"track": track, "final_bpc": final, "curve": curve, "health": health,
            "steps": TOTAL_STEPS, "minutes": round((time.time() - t0) / 60, 2)}


def main() -> None:
    print(f"device={DEVICE} {torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else ''}")
    ck, struct_table, train_ids, val_ids, oov, vocab_size = load_data()
    print(f"train={train_ids.numel():,}자 val={val_ids.numel():,}자 "
          f"vocab={vocab_size} OOV={oov:.4%}")

    tracks = ["A_float60G", "B_cold_hard", "C_cold_anneal", "E_seed_hard", "D_seed_anneal"]
    results = {}
    for t in tracks:
        print(f"\n=== {t} ===")
        results[t] = run_track(t, ck, struct_table, train_ids, val_ids, vocab_size)

    B = results["B_cold_hard"]["final_bpc"]
    C = results["C_cold_anneal"]["final_bpc"]
    D = results["D_seed_anneal"]["final_bpc"]
    E = results["E_seed_hard"]["final_bpc"]
    A = results["A_float60G"]["final_bpc"]

    total = B - D            # 양수 = D 가 좋음
    anneal_only = B - C
    seed_only = B - E
    interaction = total - anneal_only - seed_only

    if D < B - 0.05:
        verdict = "SEED_ANNEAL_PASS"
    elif D > B + 0.05:
        verdict = "SEED_ANNEAL_FAIL"
    else:
        verdict = "PATH_NEUTRAL"

    summary = {
        "verdict": verdict,
        "bpc": {"A_float60G": A, "B_cold_hard": B, "C_cold_anneal": C,
                "E_seed_hard": E, "D_seed_anneal": D},
        "delta_vs_cold_hard": {"total_D": total, "anneal_only_C": anneal_only,
                               "seed_only_E": seed_only, "interaction": interaction},
        "binarization_tax_D_vs_float": D - A,
        "config": {"steps": TOTAL_STEPS, "anneal_steps": ANNEAL_STEPS,
                   "hard_fraction": round(1 - ANNEAL_STEPS / TOTAL_STEPS, 3),
                   "seq": SEQ_LEN, "batch": BATCH, "lr": LR, "seed": SEED,
                   "train_chars": int(train_ids.numel()), "val_chars": int(val_ids.numel())},
        "limits": "로컬 500K자 소규모 — 절대 BPC는 콜랩 본선과 비교 불가, 트랙 간 상대비교만 유효",
    }
    results["_summary"] = summary
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 56)
    print(f"판정: {verdict}")
    for k, v in summary["bpc"].items():
        print(f"  {k:16s} {v:.4f}")
    print(f"  총효과 D vs B      {total:+.4f}")
    print(f"  anneal 단독 (C)    {anneal_only:+.4f}")
    print(f"  seed 단독 (E)      {seed_only:+.4f}")
    print(f"  상호작용           {interaction:+.4f}")
    print(f"  이진화 세금 D-A    {D - A:+.4f}")
    print(f"→ {RESULTS_PATH}")


if __name__ == "__main__":
    main()
