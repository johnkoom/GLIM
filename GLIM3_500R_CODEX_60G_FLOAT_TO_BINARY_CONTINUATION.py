from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_500L_SEED_ANNEAL_BINARIZATION as C500


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_500R_CODEX_60G_FLOAT_TO_BINARY_CONTINUATION_CARD.md"
OUTPUT = ROOT / "_glim3_500r_local" / "glim3_500r_results.json"
SEED = 20260812
SEQ = 64
BATCH = 2
TRAIN_WINDOWS = 32
VAL_WINDOWS = 64
STEPS = 32
ANNEAL_STEPS = 24
LR = 3.0e-4
DEADLINE = 600.0


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_tensor(x: torch.Tensor) -> str:
    a = x.detach().cpu().contiguous().numpy()
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def parameter_sha(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        a = value.detach().cpu().contiguous().numpy()
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class SignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad * (x.abs() <= 1.0).to(grad.dtype)


class CompareBinLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool, binarize_act: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, std=0.02)
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        self.binarize_act = bool(binarize_act)
        self.mode = "hard"
        self.value = 1.0

    def _hard_weight(self) -> torch.Tensor:
        alpha = self.weight.abs().mean(dim=1, keepdim=True).detach()
        return SignSTE.apply(self.weight) * alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hard_w = self._hard_weight()
        if self.mode == "hard":
            w = hard_w
            z = SignSTE.apply(x) if self.binarize_act else x
        elif self.mode == "claude_tau":
            tau = float(self.value)
            alpha = self.weight.abs().mean(dim=1, keepdim=True).detach()
            w = torch.tanh(self.weight / tau) * alpha
            z = torch.tanh(x / tau) if self.binarize_act else x
        elif self.mode == "codex_blend":
            lam = float(self.value)
            w = torch.lerp(self.weight, hard_w, lam)
            z = torch.lerp(x, SignSTE.apply(x), lam) if self.binarize_act else x
        elif self.mode == "float":
            w, z = self.weight, x
        else:
            raise ValueError(self.mode)
        return F.linear(z, w, self.bias)


def set_mode(model: nn.Module, mode: str, value: float = 1.0) -> None:
    for module in model.modules():
        if isinstance(module, CompareBinLinear):
            module.mode = mode
            module.value = float(value)


def build_seed(ck: dict, struct_table: torch.Tensor, device: torch.device) -> nn.Module:
    model = C500.GLIM500Model(struct_table, binarize=True).to(device)
    target = model.state_dict()
    loaded = 0
    for key, value in ck["model_state"].items():
        if key in target and target[key].shape == value.shape:
            target[key] = value.detach().clone()
            loaded += 1
    model.load_state_dict(target, strict=True)
    if loaded < 100:
        raise RuntimeError(f"too few checkpoint tensors loaded: {loaded}")
    return model


def build_float(ck: dict, struct_table: torch.Tensor, device: torch.device) -> nn.Module:
    model = C500.GLIM500Model(struct_table, binarize=False).to(device)
    model.load_state_dict(ck["model_state"], strict=True)
    return model


def fixed_windows(ids: torch.Tensor, count: int, seq: int, seed: int) -> torch.Tensor:
    high = int(ids.numel() - seq - 1)
    # 전체 구간에 고르게 놓아 창끼리 겹치지 않게 한다. seed는 고정 위상만 정한다.
    spacing = high // count
    if spacing <= seq:
        raise RuntimeError("not enough data for non-overlapping windows")
    offset = seed % max(1, spacing - seq)
    starts = offset + np.arange(count, dtype=np.int64) * spacing
    return torch.stack([ids[int(s): int(s) + seq + 1] for s in starts])


@torch.inference_mode()
def evaluate(model: nn.Module, windows: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    nll = 0.0
    correct = 0
    total = 0
    for start in range(0, windows.shape[0], 4):
        batch = windows[start:start + 4].to(device)
        logits = model(batch[:, :-1])
        y = batch[:, 1:]
        nll += float(F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum"))
        correct += int((logits.argmax(-1) == y).sum())
        total += int(y.numel())
    return {
        "bpc": nll / total / math.log(2.0),
        "accuracy": correct / total,
        "tokens": total,
    }


def schedule(track: str, step: int) -> tuple[str, float]:
    if track == "hard" or step >= ANNEAL_STEPS:
        return "hard", 1.0
    r = step / max(ANNEAL_STEPS - 1, 1)
    if track == "claude_tau":
        # 500L 원본 구현처럼 분모가 ANNEAL_STEPS라 마지막 연화 스텝 뒤 hard로 뛴다.
        r_claude = step / max(ANNEAL_STEPS, 1)
        tau = 1.0 * ((0.02 / 1.0) ** r_claude)
        return "claude_tau", tau
    if track == "codex_blend":
        lam = 3.0 * r * r - 2.0 * r * r * r
        return "codex_blend", lam
    raise ValueError(track)


def train_arm(
    track: str,
    ck: dict,
    struct_table: torch.Tensor,
    train: torch.Tensor,
    val: torch.Tensor,
    device: torch.device,
) -> dict:
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    model = build_seed(ck, struct_table, device)
    initial_sha = parameter_sha(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    curve = []
    hard_steps = 0
    t0 = time.perf_counter()
    model.train()
    for step in range(STEPS):
        mode, value = schedule(track, step)
        set_mode(model, mode, value)
        hard_steps += int(mode == "hard")
        index = (step * BATCH) % TRAIN_WINDOWS
        rows = torch.arange(index, index + BATCH) % TRAIN_WINDOWS
        batch = train[rows].to(device)
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss in {track}")
        if step in (0, ANNEAL_STEPS - 1, STEPS - 1):
            curve.append({"step": step + 1, "mode": mode, "value": value,
                          "train_bpc": float(loss.detach()) / math.log(2.0)})
    set_mode(model, "hard", 1.0)
    metrics = evaluate(model, val, device)
    metrics.update({
        "track": track,
        "initial_parameter_sha256": initial_sha,
        "hard_steps": hard_steps,
        "final_mode": "hard",
        "curve": curve,
        "elapsed_seconds": time.perf_counter() - t0,
    })
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def score100(float_bpc: float, hard_bpc: float, method_bpc: float) -> float | None:
    denominator = hard_bpc - float_bpc
    if denominator <= 0:
        return None
    return round(100.0 * min(1.0, max(0.0, (hard_bpc - method_bpc) / denominator)), 3)


def self_test() -> dict:
    torch.manual_seed(1)
    layer = CompareBinLinear(7, 5, True, True).eval()
    x = torch.randn(3, 7)
    set_mode(layer, "float")
    ref = layer(x)
    set_mode(layer, "codex_blend", 0.0)
    blend0 = layer(x)
    set_mode(layer, "codex_blend", 1.0)
    blend1 = layer(x)
    set_mode(layer, "hard")
    hard = layer(x)
    checks = {
        "blend_zero_float_exact": torch.equal(ref, blend0),
        "blend_one_hard_exact": torch.equal(blend1, hard),
        "hard_tail_steps_8": sum(schedule("codex_blend", s)[0] == "hard" for s in range(STEPS)) == 8,
        "claude_schedule_exact": schedule("claude_tau", 0) == ("claude_tau", 1.0) and abs(schedule("claude_tau", 23)[1] - (0.02 ** (23 / 24))) < 1e-12,
        "score_anchor": score100(2.0, 4.0, 2.0) == 100.0,
        "score_hard": score100(2.0, 4.0, 4.0) == 0.0,
    }
    return {"verdict": "GLIM3_500R_SELF_TEST_PASS" if all(checks.values()) else "GLIM3_500R_SELF_TEST_FAIL",
            "checks": checks}


def run() -> dict:
    started = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("registered local comparison requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    C500.DEVICE = device
    C500.SCAN_CHUNK = SEQ
    C500.BinLinear = CompareBinLinear

    ck, struct_table, train_ids, val_ids, oov, vocab_size = C500.load_data()
    train = fixed_windows(train_ids, TRAIN_WINDOWS, SEQ, SEED)
    val = fixed_windows(val_ids, VAL_WINDOWS, SEQ, SEED + 1)
    train_sha = sha_tensor(train)
    val_sha = sha_tensor(val)

    float_model = build_float(ck, struct_table, device).eval()
    float_metrics = evaluate(float_model, val, device)
    blend_model = build_seed(ck, struct_table, device).eval()
    probe = val[:1, :-1].to(device)
    reference = float_model(probe)
    set_mode(blend_model, "codex_blend", 0.0)
    blend_zero_error = float((reference - blend_model(probe)).abs().max())
    del float_model, blend_model, reference, probe
    torch.cuda.empty_cache()

    arms = {}
    for track in ("hard", "claude_tau", "codex_blend"):
        arms[track] = train_arm(track, ck, struct_table, train, val, device)
    initial_shas = {v["initial_parameter_sha256"] for v in arms.values()}
    hard_bpc = arms["hard"]["bpc"]
    for track in ("hard", "claude_tau", "codex_blend"):
        arms[track]["score_100"] = score100(float_metrics["bpc"], hard_bpc, arms[track]["bpc"])

    elapsed = time.perf_counter() - started
    checks = {
        "self_test": self_test()["verdict"] == "GLIM3_500R_SELF_TEST_PASS",
        "blend_zero_matches_float": blend_zero_error <= 1e-6,
        "same_initial_parameters": len(initial_shas) == 1,
        "same_input_contract": train.shape == (TRAIN_WINDOWS, SEQ + 1) and val.shape == (VAL_WINDOWS, SEQ + 1),
        "hard_tail_exact": (
            arms["hard"]["hard_steps"] == STEPS
            and arms["claude_tau"]["hard_steps"] == STEPS - ANNEAL_STEPS
            and arms["codex_blend"]["hard_steps"] == STEPS - ANNEAL_STEPS
            and all(a["final_mode"] == "hard" for a in arms.values())
        ),
        "finite": all(math.isfinite(a["bpc"]) and math.isfinite(a["accuracy"]) for a in arms.values()),
        "all_validation_tokens": all(a["tokens"] == 4096 for a in arms.values()) and float_metrics["tokens"] == 4096,
        "within_600_seconds": elapsed <= DEADLINE,
    }
    direct = arms["codex_blend"]["bpc"] <= hard_bpc - 0.01
    score_gap = None
    if arms["codex_blend"]["score_100"] is not None and arms["claude_tau"]["score_100"] is not None:
        score_gap = round(arms["codex_blend"]["score_100"] - arms["claude_tau"]["score_100"], 3)
    verdict = "GLIM3_500R_DIRECT_PASS" if all(checks.values()) and direct else "GLIM3_500R_DIRECT_FAIL"
    result = {
        "verdict": verdict,
        "claim_boundary": "small-data partial-binary path probe; ordinary CUDA matmul, not packed XNOR",
        "device": torch.cuda.get_device_name(0),
        "elapsed_seconds": elapsed,
        "assets": {
            "checkpoint_sha256": sha_file(Path(C500.CKPT_PATH)),
            "cache_sha256": sha_file(Path(C500.CACHE_PATH)),
            "card_sha256": sha_file(CARD),
            "claude_source_sha256": sha_file(ROOT / "GLIM3_500L_SEED_ANNEAL_BINARIZATION.py"),
            "train_windows_sha256": train_sha,
            "validation_windows_sha256": val_sha,
        },
        "contract": {
            "unique_train_characters": TRAIN_WINDOWS * (SEQ + 1),
            "training_token_occurrences_per_arm": STEPS * BATCH * SEQ,
            "validation_tokens": 4096,
            "steps_per_arm": STEPS,
            "anneal_steps": ANNEAL_STEPS,
            "hard_steps": STEPS - ANNEAL_STEPS,
            "oov_rate": oov,
            "vocab_size": vocab_size,
        },
        "float_anchor": float_metrics,
        "arms": arms,
        "score_formula": "100*clamp((hard_bpc-method_bpc)/(hard_bpc-float_bpc),0,1)",
        "score_gap_codex_minus_claude": score_gap,
        "raw_bpc_gap_codex_minus_claude": arms["codex_blend"]["bpc"] - arms["claude_tau"]["bpc"],
        "direct_activation_codex_bpc_better_than_hard_by_0_01": direct,
        "checks": checks,
        "blend_zero_max_error": blend_zero_error,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = self_test() if args.self_test else run()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
