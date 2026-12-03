# ============================================================
# GLIM2 07 — PTQ 무학습 이진화 샌드백 (eval-only, 학습 0)
# ============================================================
# 계보:
#   - GLIM2_03: 부위별 가중치 이진화(BWN: α·sign) + STE 재학습(QAT) 가격표.
#   - GLIM2_07(이 파일): 같은 부위 분할, 재학습 0. 완주한 J05 float 몸체
#     체크포인트에 α·sign만 적용하고 즉시 평가. 원리 차이 = "학습 보정 유무".
#   - 그록 제안(2026-07-23)에서 GPTQ/Hessian은 기각, PTQ 하한선 아이디어만 채택.
#
# 목적 (사전등록 — GLIM2_07_PTQ_SANDBAG_실험카드.md):
#   "기계적 양자화 이진"의 BPC 하한선 숫자를 뽑는다. 글림5/글림3 네이티브
#   이진기계가 이겨야 할 샌드백. 개선 실험이 아니므로 성공/실패 판정 없음 —
#   숫자 기록만.
#
# 이중 잣대 (둘 다 기록):
#   (a) 글림5 본선: korean_corpus.txt chars [45M,50M) val 슬라이스, SEQ 256,
#       1024 윈도우, rng seed 42+9000 (GLIM5_08 final eval과 동일 선택식).
#   (b) GLIM3_101 200M 트랙: 같은 corpus chars [180M,200M) val 슬라이스,
#       SEQ 256, 1024 윈도우, rng seed 42+101_201 (EVAL_SEED_101 동일).
#   BPC = CE / ln2 (양쪽 파일과 동일식). J05는 1G 전체를 학습에서 봤으므로
#   두 슬라이스 모두 leak — 샌드백이 유리해지는 방향이라 승리 주장에 보수적.
#   J05 학습창은 1792였고 여기선 잣대 정의를 따라 256으로 평가 — regime
#   mismatch는 모든 트랙에 동일 적용이므로 트랙 간 Δ에는 중립.
#
# 트랙 (한 트랙 = 이진화 부위 1개, 전부 무학습):
#   f_base  이진화 없음 (float 원본 = in-file 기준선)
#   p_emb   glim_emb.net.0 (58->512)      — 글림 만남 지점
#   p_body  blocks.*.tm.W_r/W_k/W_v/W_o + blocks.*.cm.0/cm.3
#   p_head  head (512->V)
#   p_all   위 전부
#   이진화 제외(표준 BWN 관례): LayerNorm, bias, mu_*, decay w, struct_table.
#
# 게이트 (사전등록, 카드 개정 1 반영):
#   G1 무결성: strict state_dict load + vocab SHA256 일치 + struct_table 행수
#      = len(vocab)+1. (J05 기록치 ±0.005 앵커는 seq 1792 기준이라 이 잣대엔
#      부재 — f_base BPC를 각 잣대의 float 기준선으로 기록하는 것으로 대체.)
#   G2 각 p_* 트랙 BPC + Δ(vs f_base) 기록.
#   G3 부위별 Δ 서열 기록 (GLIM2_03 QAT 서열과 방향 비교는 판정문에서).
#   G4 p_all = 글림5/글림3 판정문 인용용 공식 샌드백 수치.
#
# 금지: GPTQ/Hessian, fine-tune, struct_table 접촉, 트랙 추가 sweep.
# ============================================================

from __future__ import annotations

import hashlib
import json
import math
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def prepare_colab_drive() -> None:
    try:
        from google.colab import drive
    except ImportError:
        return
    drive.mount("/content/drive", force_remount=False)


prepare_colab_drive()


CHECKPOINT_PATH = os.environ.get(
    "GLIM2_07_CHECKPOINT",
    "/content/drive/MyDrive/GLIM_J_COMP/glim_j_05_longctx_1g_ep1.pt",
)
CORPUS_PATH = os.environ.get(
    "GLIM_CORPUS_PATH", "/content/drive/MyDrive/korean_corpus.txt"
)
RESULTS_PATH = os.environ.get(
    "GLIM2_07_RESULTS",
    "/content/drive/MyDrive/glim2_07_ptq_sandbag_results.json",
)

# J05/GLIM48 계열 고정 상수 (GLIM_48_COLAB.py와 동일)
STRUCT_DIM = 58
DECAY_W_MAX = -0.001
HIDDEN = 512
N_LAYERS = 6
DROPOUT = 0.1
SCAN_CHUNK = 8
ORIGINAL_VOCAB_CHARS = 200_000_000
UNK_ID = 0
EXPECTED_VOCAB_SHA256 = (
    "6d39417cfca39a6ddeea1f46ff20f06962083787b8a244ab9a4a5ec072b4d396"
)

# 잣대 정의 (사전등록 — 위 헤더 참조)
SEQ_LEN = 256
EVAL_WINDOWS = 1024
EVAL_BATCH_SIZE = 64
YARDSTICKS = {
    "glim5_common_val": {
        "char_start": 45_000_000,
        "char_end": 50_000_000,
        "seed": 42 + 9000,
    },
    "glim3_101_200m_val": {
        "char_start": 180_000_000,
        "char_end": 200_000_000,
        "seed": 42 + 101_201,
    },
}

BINARIZE_KEY_SETS = {
    "p_emb": ["glim_emb.net.0.weight"],
    "p_body": [
        f"blocks.{layer}.{name}.weight"
        for layer in range(N_LAYERS)
        for name in ("tm.W_r", "tm.W_k", "tm.W_v", "tm.W_o", "cm.0", "cm.3")
    ],
    "p_head": ["head.weight"],
}
BINARIZE_KEY_SETS["p_all"] = (
    BINARIZE_KEY_SETS["p_emb"]
    + BINARIZE_KEY_SETS["p_body"]
    + BINARIZE_KEY_SETS["p_head"]
)
TRACKS = ("f_base", "p_emb", "p_body", "p_head", "p_all")


# ------------------------------------------------------------
# 모델 정의 — GLIM_48_COLAB.py에서 그대로 복사 (checkpoint-family exact)
# ------------------------------------------------------------
class GLIMFeatureProjection(nn.Module):
    """Exact checkpoint-family projection used by GLIM-J00/J05."""

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STRUCT_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames)


class RWKVTimeMixing(nn.Module):
    """Exact checkpoint-family recurrent time-mixing operator."""

    def __init__(
        self,
        dim: int,
        scan_chunk: int,
        decay_w_max: float | None = None,
    ) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)
        self.chunk_size = max(1, int(scan_chunk))
        self.decay_w_max = float(
            DECAY_W_MAX if decay_w_max is None else decay_w_max
        )

    @staticmethod
    def _parallel_decay_scan(
        state: torch.Tensor, updates: torch.Tensor, decay: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, chunk_length, dim = updates.shape
        if chunk_length == 0:
            return updates, state
        steps = torch.arange(
            chunk_length, device=updates.device, dtype=updates.dtype
        )
        decay_view = decay.view(1, 1, dim)
        step_delta = (
            steps.view(chunk_length, 1) - steps.view(1, chunk_length) - 1
        )
        valid = (step_delta >= 0).unsqueeze(-1)
        local_kernel = torch.pow(
            decay_view,
            step_delta.clamp_min(0).to(updates.dtype).unsqueeze(-1),
        )
        local_kernel = torch.where(
            valid, local_kernel, torch.zeros_like(local_kernel)
        )
        local_previous = torch.einsum("bid,jid->bjd", updates, local_kernel)
        state_scale = torch.pow(
            decay_view, steps.view(1, chunk_length, 1)
        )
        state_before = state.unsqueeze(1) * state_scale + local_previous
        tail_scale = torch.pow(
            decay_view,
            (chunk_length - 1 - steps).view(1, chunk_length, 1),
        )
        state_end = (
            state * torch.pow(decay, chunk_length).view(1, dim)
            + torch.sum(updates * tail_scale, dim=1)
        )
        return state_before, state_end

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        mix_r = torch.sigmoid(self.mu_r)
        mix_k = torch.sigmoid(self.mu_k)
        mix_v = torch.sigmoid(self.mu_v)
        receptance = torch.sigmoid(
            self.W_r(mix_r * x + (1 - mix_r) * previous)
        )
        key = self.W_k(mix_k * x + (1 - mix_k) * previous)
        value = self.W_v(mix_v * x + (1 - mix_v) * previous)

        work_dtype = (
            torch.float32
            if x.dtype in (torch.float16, torch.bfloat16)
            else x.dtype
        )
        decay = torch.exp(
            torch.clamp(self.w, max=self.decay_w_max)
        ).to(dtype=work_dtype)
        weight = torch.exp(
            torch.clamp(
                self.w.to(dtype=work_dtype).view(1, 1, dim)
                + key.to(dtype=work_dtype),
                max=30.0,
            )
        )
        weighted_value = weight * value.to(dtype=work_dtype)
        numerator = torch.zeros(
            batch, dim, device=x.device, dtype=work_dtype
        )
        denominator = torch.zeros(
            batch, dim, device=x.device, dtype=work_dtype
        )
        output = torch.empty(
            batch, length, dim, device=x.device, dtype=work_dtype
        )
        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            numerator_before, numerator = self._parallel_decay_scan(
                numerator, weighted_value[:, start:end], decay
            )
            denominator_before, denominator = self._parallel_decay_scan(
                denominator, weight[:, start:end], decay
            )
            output[:, start:end] = numerator_before / (
                denominator_before + 1e-8
            )
        return self.W_o(
            (receptance.to(dtype=work_dtype) * output).to(dtype=x.dtype)
        )


class RWKVBlock(nn.Module):
    """Exact checkpoint-family residual RWKV block."""

    def __init__(
        self,
        dim: int,
        dropout: float,
        scan_chunk: int,
        decay_w_max: float | None = None,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim, scan_chunk, decay_w_max)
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


class GLIMLookupProjection(GLIMFeatureProjection):
    """Checkpoint-compatible v41 deterministic GLIM projection."""

    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__(HIDDEN, DROPOUT)
        self.register_buffer(
            "struct_table", struct_table.detach().clone().float()
        )

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        return super().forward(self.struct_table[char_ids])


class GLIMLongContextLM(nn.Module):
    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__()
        vocab_size = int(struct_table.shape[0])
        self.glim_emb = GLIMLookupProjection(struct_table)
        self.blocks = nn.ModuleList(
            [RWKVBlock(HIDDEN, DROPOUT, SCAN_CHUNK) for _ in range(N_LAYERS)]
        )
        self.head = nn.Linear(HIDDEN, vocab_size)

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.glim_emb(char_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return self.head(hidden)


# ------------------------------------------------------------
# 체크포인트/데이터 (GLIM_48_COLAB.py 로직 축약 복사)
# ------------------------------------------------------------
def state_dict_from_payload(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("model_state", "state_dict", "model"):
            candidate = payload.get(key)
            if isinstance(candidate, dict):
                return candidate
        if payload and all(
            isinstance(value, torch.Tensor) for value in payload.values()
        ):
            return payload
    raise ValueError("checkpoint does not contain a model state dict")


def normalized_state_dict(
    state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    normalized: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        clean = key
        for prefix in ("_orig_mod.", "module."):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
        normalized[clean] = value
    return normalized


def load_text_and_vocab(corpus_path: Path) -> tuple[str, list[str], str]:
    with corpus_path.open("r", encoding="utf-8") as handle:
        text = handle.read(ORIGINAL_VOCAB_CHARS)
    if len(text) < ORIGINAL_VOCAB_CHARS:
        raise RuntimeError(
            f"corpus too short: {len(text):,} < {ORIGINAL_VOCAB_CHARS:,}"
        )
    chars = sorted(set(text))
    digest = hashlib.sha256("".join(chars).encode("utf-8")).hexdigest()
    return text, chars, digest


def encode_slice(text: str, chars: list[str], start: int, end: int) -> np.ndarray:
    lookup = np.zeros(0x110000, dtype=np.int32)
    for token_id, char in enumerate(chars, start=1):
        lookup[ord(char)] = token_id
    codes = np.frombuffer(
        text[start:end].encode("utf-32-le"), dtype="<u4"
    )
    ids = lookup[codes]
    del lookup
    return ids


def select_starts(val_length: int, seed: int) -> np.ndarray:
    starts = np.arange(max(val_length - SEQ_LEN, 0), dtype=np.int64)
    rng = np.random.default_rng(seed)
    sample_count = min(EVAL_WINDOWS, len(starts))
    selected = rng.choice(len(starts), size=sample_count, replace=False)
    return starts[selected]


# ------------------------------------------------------------
# PTQ 이진화 (α·sign, 행별 α = |W| 평균) — 학습/STE 없음
# ------------------------------------------------------------
def binarize_weight(weight: torch.Tensor) -> torch.Tensor:
    if weight.dim() != 2:
        raise ValueError(f"expected 2-d weight, got {tuple(weight.shape)}")
    alpha = weight.abs().mean(dim=1, keepdim=True)
    signs = torch.where(
        weight >= 0,
        torch.ones_like(weight),
        -torch.ones_like(weight),
    )
    return alpha * signs


def binarized_state(
    base_state: dict[str, torch.Tensor], keys: list[str]
) -> tuple[dict[str, torch.Tensor], int]:
    state = deepcopy(base_state)
    binarized_params = 0
    for key in keys:
        if key not in state:
            raise KeyError(f"binarize target missing from checkpoint: {key}")
        state[key] = binarize_weight(state[key].float())
        binarized_params += state[key].numel()
    return state, binarized_params


# ------------------------------------------------------------
# 평가 (BPC = CE / ln2 — 양 잣대 파일과 동일식)
# ------------------------------------------------------------
@torch.no_grad()
def evaluate_bpc(
    model: GLIMLongContextLM,
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    offsets = np.arange(SEQ_LEN + 1, dtype=np.int64)
    total_loss = 0.0
    total_tokens = 0
    for offset in range(0, len(starts), EVAL_BATCH_SIZE):
        batch_starts = starts[offset : offset + EVAL_BATCH_SIZE]
        sequences = ids[batch_starts[:, None] + offsets[None, :]]
        tensor = torch.from_numpy(
            sequences.astype(np.int64, copy=False)
        ).to(device)
        logits = model(tensor[:, :-1])
        token_loss = F.cross_entropy(
            logits.float().transpose(1, 2), tensor[:, 1:], reduction="none"
        )
        total_loss += float(token_loss.sum())
        total_tokens += int(token_loss.numel())
    ce = total_loss / max(1, total_tokens)
    return {
        "ce": ce,
        "bpc": float(ce / math.log(2.0)),
        "windows": int(len(starts)),
        "tokens": int(total_tokens),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    corpus_path = Path(CORPUS_PATH)
    checkpoint_path = Path(CHECKPOINT_PATH)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    payload = torch.load(checkpoint_path, map_location="cpu")
    base_state = normalized_state_dict(state_dict_from_payload(payload))
    if "glim_emb.struct_table" not in base_state:
        raise RuntimeError("checkpoint has no glim_emb.struct_table")
    struct_table = base_state["glim_emb.struct_table"]

    print(f"[DATA] reading {corpus_path}")
    text, chars, vocab_hash = load_text_and_vocab(corpus_path)
    # G1 무결성
    if vocab_hash != EXPECTED_VOCAB_SHA256:
        raise RuntimeError(
            f"vocab SHA256 mismatch: {vocab_hash} != {EXPECTED_VOCAB_SHA256}"
        )
    if len(chars) + 1 != int(struct_table.shape[0]):
        raise RuntimeError(
            f"vocab/struct_table mismatch: {len(chars) + 1} != "
            f"{int(struct_table.shape[0])}"
        )
    print(f"[G1] vocab sha256 ok, vocab={len(chars) + 1:,}")

    yardstick_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, spec in YARDSTICKS.items():
        ids = encode_slice(text, chars, spec["char_start"], spec["char_end"])
        starts = select_starts(len(ids), spec["seed"])
        unk_rate = float(np.count_nonzero(ids == UNK_ID) / max(1, ids.size))
        print(
            f"[YARDSTICK] {name} chars={len(ids):,} windows={len(starts)} "
            f"unk={unk_rate:.6%}"
        )
        yardstick_data[name] = (ids, starts)
    del text

    model = GLIMLongContextLM(struct_table).to(device)
    results: dict[str, Any] = {
        "experiment": "glim2_07_ptq_sandbag",
        "checkpoint": str(checkpoint_path),
        "corpus": str(corpus_path),
        "vocab_sha256": vocab_hash,
        "seq_len": SEQ_LEN,
        "eval_windows": EVAL_WINDOWS,
        "binarization": "alpha_sign_rowwise_mean_abs, no retraining",
        "excluded_from_binarization": [
            "LayerNorm",
            "bias",
            "mu_r/mu_k/mu_v",
            "decay w",
            "struct_table",
        ],
        "notes": [
            "sandbag lower-bound experiment: no pass/fail verdict",
            "both val slices were inside J05 training data (conservative "
            "direction for native-binary win claims)",
            "eval at seq 256 vs J05 train seq 1792: regime mismatch is "
            "identical across tracks, neutral for deltas",
        ],
        "tracks": {},
    }

    for track in TRACKS:
        if track == "f_base":
            state, binarized_params = base_state, 0
        else:
            state, binarized_params = binarized_state(
                base_state, BINARIZE_KEY_SETS[track]
            )
        incompatible = model.load_state_dict(state, strict=True)
        assert not incompatible.missing_keys
        assert not incompatible.unexpected_keys
        track_result: dict[str, Any] = {
            "binarized_params": binarized_params
        }
        for name, (ids, starts) in yardstick_data.items():
            metrics = evaluate_bpc(model, ids, starts, device)
            track_result[name] = metrics
            print(
                f"[EVAL] {track:7s} {name:20s} "
                f"bpc={metrics['bpc']:.4f} ce={metrics['ce']:.4f}"
            )
        results["tracks"][track] = track_result

    for name in YARDSTICKS:
        base_bpc = results["tracks"]["f_base"][name]["bpc"]
        print(f"\n== {name} (f_base bpc={base_bpc:.4f}) ==")
        for track in TRACKS[1:]:
            bpc = results["tracks"][track][name]["bpc"]
            results["tracks"][track][f"{name}_delta_vs_f_base"] = (
                bpc - base_bpc
            )
            print(f"  {track:7s} bpc={bpc:.4f} delta={bpc - base_bpc:+.4f}")

    results_path = Path(RESULTS_PATH)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    print(f"\n[SAVE] {results_path}")


if __name__ == "__main__":
    main()
