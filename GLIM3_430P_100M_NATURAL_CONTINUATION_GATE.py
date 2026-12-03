#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 430P: <1% natural continuation gate for the registered 200M run."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
CORE_PATH = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
CARD_PATH = ROOT / "GLIM3_430P_100M_자연이어학습_직접관문_CARD.md"
CHECKPOINT_PATH = ROOT / "glim3_101_100m_ep1_final.pt"
CORPUS_PATH = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")
OUTPUT_DIR = ROOT / "_glim3_430p_local"
RESULT_PATH = OUTPUT_DIR / "glim3_430p_v2_results.json"

CODE_VERSION = "GLIM3_430P_100M_NATURAL_CONTINUATION_GATE_V2_EFFECTIVE_BATCH_512"
EXPECTED_CHECKPOINT_SHA256 = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
EXPECTED_CHECKPOINT_VERSION = "GLIM3_101_ROLE_ASSEMBLY_100M_200M_EP1"
TRAIN_SOURCE_START = 100_000_000
TRAIN_WINDOWS = 1_024
SEQ_LEN = 256
WINDOW_CHARS = SEQ_LEN + 1
TRAIN_SOURCE_END = TRAIN_SOURCE_START + TRAIN_WINDOWS * WINDOW_CHARS
VAL_SOURCE_START = 45_000_000
VAL_SOURCE_END = 50_000_000
VAL_WINDOWS = 256
VAL_SEED = 430_201
TRAIN_ORDER_SEED = 430_101
BATCH_SIZE = 4
EVAL_BATCH_SIZE = 16
EFFECTIVE_BATCH_SIZE = 512
ACCUMULATION_STEPS = EFFECTIVE_BATCH_SIZE // BATCH_SIZE
LR_EXPECTED = 8e-5
DEADLINE_SECONDS = 600.0
Q_SCALE = 8.0


class GateError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def import_core(device: torch.device) -> Any:
    spec = importlib.util.spec_from_file_location("glim3_430_core", CORE_PATH)
    if spec is None or spec.loader is None:
        raise GateError("cannot import GLIM3 core")
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    core.DEVICE = device
    core.SEQ_LEN = SEQ_LEN
    core.BATCH_SIZE = BATCH_SIZE
    core.EVAL_BATCH_SIZE = EVAL_BATCH_SIZE
    core.USE_AMP = device.type == "cuda"
    core.AMP_DTYPE = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    core.USE_SCALER = core.USE_AMP and core.AMP_DTYPE == torch.float16
    core.USE_LAYER_CHECKPOINT = True
    return core


def load_payload() -> dict[str, Any]:
    if sha256_file(CHECKPOINT_PATH) != EXPECTED_CHECKPOINT_SHA256:
        raise GateError("checkpoint hash mismatch")
    payload = torch.load(
        CHECKPOINT_PATH, map_location="cpu", weights_only=False, mmap=True
    )
    if payload.get("code_version") != EXPECTED_CHECKPOINT_VERSION:
        raise GateError("checkpoint version mismatch")
    if payload.get("complete") is not True or int(payload.get("data_m", -1)) != 100:
        raise GateError("checkpoint completion contract mismatch")
    if payload.get("char2idx", {}).get("<UNK>") != 0:
        raise GateError("checkpoint vocabulary contract mismatch")
    return payload


def encode_text(text: str, char2idx: dict[str, int]) -> tuple[np.ndarray, int]:
    values = np.fromiter(
        (char2idx.get(character, 0) for character in text),
        dtype=np.int32,
        count=len(text),
    )
    return values, int(np.sum(values == 0))


def load_data(char2idx: dict[str, int]) -> dict[str, Any]:
    with CORPUS_PATH.open("r", encoding="utf-8") as handle:
        text = handle.read(TRAIN_SOURCE_END)
    if len(text) < TRAIN_SOURCE_END:
        raise GateError("corpus shorter than registered continuation region")
    train_text = text[TRAIN_SOURCE_START:TRAIN_SOURCE_END]
    val_text = text[VAL_SOURCE_START:VAL_SOURCE_END]
    del text
    train_ids, train_oov = encode_text(train_text, char2idx)
    val_ids, val_oov = encode_text(val_text, char2idx)
    del train_text, val_text
    train_starts = np.arange(TRAIN_WINDOWS, dtype=np.int64) * WINDOW_CHARS
    if int(train_starts[-1] + WINDOW_CHARS) != len(train_ids):
        raise GateError("registered non-overlap window layout mismatch")
    rng = np.random.default_rng(VAL_SEED)
    val_starts = rng.choice(
        len(val_ids) - WINDOW_CHARS,
        size=VAL_WINDOWS,
        replace=False,
    ).astype(np.int64)
    return {
        "train_ids": train_ids,
        "train_starts": train_starts,
        "val_ids": val_ids,
        "val_starts": val_starts,
        "audit": {
            "train_source": [TRAIN_SOURCE_START, TRAIN_SOURCE_END],
            "validation_source": [VAL_SOURCE_START, VAL_SOURCE_END],
            "train_windows": TRAIN_WINDOWS,
            "train_next_tokens_per_arm": TRAIN_WINDOWS * SEQ_LEN,
            "two_arm_next_tokens": 2 * TRAIN_WINDOWS * SEQ_LEN,
            "train_nonoverlap": True,
            "train_prior_100m_overlap": 0,
            "train_validation_overlap": 0,
            "train_oov": train_oov,
            "validation_oov": val_oov,
            "train_starts_sha256": hashlib.sha256(train_starts.tobytes()).hexdigest(),
            "validation_starts_sha256": hashlib.sha256(val_starts.tobytes()).hexdigest(),
        },
    }


def build_arm(
    core: Any, payload: dict[str, Any], device: torch.device
) -> tuple[Any, Any, torch.optim.Optimizer, torch.optim.Optimizer]:
    char2idx = payload["char2idx"]
    frame_table = payload["model_state"]["frame_table"].detach().float()
    bundle = SimpleNamespace(frame_table=frame_table, char2idx=char2idx)
    model, probe = core._build_model_101(bundle)
    model.load_state_dict(payload["model_state"], strict=True)
    probe.load_state_dict(payload["probe_state"], strict=True)
    core._set_assembly_scale_101(model, core.ASSEMBLY_WARMUP_STEPS_101)
    model = model.to(device)
    probe = probe.to(device)
    model_optimizer = torch.optim.AdamW(model.parameters(), lr=LR_EXPECTED, weight_decay=0.01)
    probe_optimizer = torch.optim.AdamW(probe.parameters(), lr=LR_EXPECTED, weight_decay=0.01)
    model_optimizer.load_state_dict(payload["core_optimizer_state"])
    probe_optimizer.load_state_dict(payload["probe_optimizer_state"])
    for optimizer in (model_optimizer, probe_optimizer):
        for state in optimizer.state.values():
            for key, value in tuple(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        for group in optimizer.param_groups:
            if not math.isclose(float(group["lr"]), LR_EXPECTED, rel_tol=0.0, abs_tol=1e-12):
                raise GateError(f"saved optimizer LR mismatch: {group['lr']}")
    return model, probe, model_optimizer, probe_optimizer


def pack(starts: np.ndarray, ids: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(WINDOW_CHARS, dtype=np.int64)
    rows = ids[starts[:, None] + offsets[None, :]]
    x = torch.as_tensor(rows[:, :-1], device=device, dtype=torch.long)
    y = torch.as_tensor(rows[:, 1:], device=device, dtype=torch.long)
    return x, y


def q3_parameters(model: Any, probe: Any) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for module in (model, probe):
        for parameter in module.parameters():
            q = torch.clamp(torch.round(parameter.detach().float().cpu() * Q_SCALE), -32, 31)
            chunks.append(q.to(torch.int8).numpy().reshape(-1))
    return np.concatenate(chunks)


def evaluate_arm(
    model: Any,
    probe: Any,
    ids: np.ndarray,
    starts: np.ndarray,
    core: Any,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    probe.eval()
    model_window_ce: list[float] = []
    probe_window_ce: list[float] = []
    model_predictions: list[np.ndarray] = []
    probe_predictions: list[np.ndarray] = []
    model_correct = 0
    probe_correct = 0
    tokens = 0
    with torch.inference_mode():
        for offset in range(0, len(starts), EVAL_BATCH_SIZE):
            batch_starts = starts[offset : offset + EVAL_BATCH_SIZE]
            x, y = pack(batch_starts, ids, device)
            with core.autocast_ctx():
                logits, states = model(x, return_states=True)
                probe_logits = probe(states)
            model_loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                y.reshape(-1), reduction="none"
            ).reshape(len(batch_starts), SEQ_LEN)
            probe_loss = F.cross_entropy(
                probe_logits.float().reshape(-1, probe_logits.size(-1)),
                y.reshape(-1), reduction="none"
            ).reshape(len(batch_starts), SEQ_LEN)
            model_pred = logits.argmax(dim=-1)
            probe_pred = probe_logits.argmax(dim=-1)
            model_window_ce.extend(model_loss.mean(dim=1).cpu().tolist())
            probe_window_ce.extend(probe_loss.mean(dim=1).cpu().tolist())
            model_predictions.append(model_pred.to(torch.int16).cpu().numpy())
            probe_predictions.append(probe_pred.to(torch.int16).cpu().numpy())
            model_correct += int((model_pred == y).sum().item())
            probe_correct += int((probe_pred == y).sum().item())
            tokens += int(y.numel())
    model_ce = np.asarray(model_window_ce, dtype=np.float64)
    probe_ce = np.asarray(probe_window_ce, dtype=np.float64)
    return {
        "tokens": tokens,
        "model_bpc": float(model_ce.mean() / math.log(2.0)),
        "probe_bpc": float(probe_ce.mean() / math.log(2.0)),
        "model_accuracy": float(model_correct / tokens),
        "probe_accuracy": float(probe_correct / tokens),
        "model_window_bpc": model_ce / math.log(2.0),
        "probe_window_bpc": probe_ce / math.log(2.0),
        "model_predictions": np.concatenate(model_predictions, axis=0),
        "probe_predictions": np.concatenate(probe_predictions, axis=0),
    }


def train_arm(
    arm: str,
    core: Any,
    payload: dict[str, Any],
    data: dict[str, Any],
    device: torch.device,
    global_started: float,
    max_windows: int,
) -> dict[str, Any]:
    torch.manual_seed(TRAIN_ORDER_SEED)
    np.random.seed(TRAIN_ORDER_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(TRAIN_ORDER_SEED)
    model, probe, model_optimizer, probe_optimizer = build_arm(core, payload, device)
    initial_q3 = q3_parameters(model, probe)
    starts = data["train_starts"][:max_windows].copy()
    np.random.default_rng(TRAIN_ORDER_SEED).shuffle(starts)
    model.train()
    probe.train()
    started = time.perf_counter()
    loss_sum = 0.0
    steps = 0
    if EFFECTIVE_BATCH_SIZE % BATCH_SIZE:
        raise GateError("effective batch must be divisible by physical batch")
    for effective_offset in range(0, len(starts), EFFECTIVE_BATCH_SIZE):
        if time.perf_counter() - global_started > DEADLINE_SECONDS:
            raise GateError(f"deadline exceeded in {arm}")
        effective_starts = starts[
            effective_offset : effective_offset + EFFECTIVE_BATCH_SIZE
        ]
        target_starts = (
            effective_starts
            if arm == "main"
            else np.roll(effective_starts, shift=1)
        )
        model_optimizer.zero_grad(set_to_none=True)
        probe_optimizer.zero_grad(set_to_none=True)
        microbatches = math.ceil(len(effective_starts) / BATCH_SIZE)
        for micro_offset in range(0, len(effective_starts), BATCH_SIZE):
            batch_starts = effective_starts[micro_offset : micro_offset + BATCH_SIZE]
            batch_target_starts = target_starts[
                micro_offset : micro_offset + BATCH_SIZE
            ]
            x, y = pack(batch_starts, data["train_ids"], device)
            if arm == "main":
                target = y
            else:
                _, target = pack(batch_target_starts, data["train_ids"], device)
            with core.autocast_ctx():
                logits, states = model(x, return_states=True)
                core_loss = core.training_cross_entropy(logits, target)
                probe_states = states[:, core.PROBE_STRIDE - 1 :: core.PROBE_STRIDE]
                probe_targets = target[:, core.PROBE_STRIDE - 1 :: core.PROBE_STRIDE]
                probe_logits = probe(probe_states)
                probe_loss = core.training_cross_entropy(probe_logits, probe_targets)
                total_loss = (core_loss + probe_loss) / microbatches
            if not torch.isfinite(total_loss).item():
                raise GateError(f"non-finite {arm} loss")
            total_loss.backward()
            loss_sum += float(core_loss.item())
        core_grad = torch.nn.utils.clip_grad_norm_(model.parameters(), core.MAX_GRAD_NORM)
        probe_grad = torch.nn.utils.clip_grad_norm_(probe.parameters(), core.MAX_GRAD_NORM)
        if not torch.isfinite(core_grad).item() or not torch.isfinite(probe_grad).item():
            raise GateError(f"non-finite {arm} gradient")
        model_optimizer.step()
        probe_optimizer.step()
        core.clamp_binary_latents(model)
        steps += 1
    evaluation = evaluate_arm(
        model, probe, data["val_ids"], data["val_starts"], core, device
    )
    final_q3 = q3_parameters(model, probe)
    elapsed = time.perf_counter() - started
    result = {
        "arm": arm,
        "steps": steps,
        "windows": int(len(starts)),
        "next_tokens": int(len(starts) * SEQ_LEN),
        "mean_train_core_loss": float(
            loss_sum / max(math.ceil(len(starts) / BATCH_SIZE), 1)
        ),
        "seconds": float(elapsed),
        "tokens_per_second": float(len(starts) * SEQ_LEN / max(elapsed, 1e-9)),
        "q3_change_rate": float(np.mean(final_q3 != initial_q3)),
        "q3": final_q3,
        "evaluation": evaluation,
    }
    del model, probe, model_optimizer, probe_optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def paired_net_win(candidate: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    delta = reference - candidate
    wins = int(np.sum(delta > 0))
    losses = int(np.sum(delta < 0))
    ties = int(len(delta) - wins - losses)
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "net_win_pp": float(100.0 * (wins - losses) / len(delta)),
        "mean_gain_bpc": float(np.mean(delta)),
    }


def strip_eval(evaluation: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in evaluation.items()
        if key not in {
            "model_window_bpc", "probe_window_bpc",
            "model_predictions", "probe_predictions",
        }
    }


def run(self_test: bool) -> dict[str, Any]:
    global_started = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise GateError("registered direct gate requires CUDA")
    core = import_core(device)
    payload = load_payload()
    data = load_data(payload["char2idx"])
    max_windows = (BATCH_SIZE * 2) if self_test else TRAIN_WINDOWS
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    base_model, base_probe, base_model_opt, base_probe_opt = build_arm(core, payload, device)
    initial_q3 = q3_parameters(base_model, base_probe)
    baseline = evaluate_arm(
        base_model,
        base_probe,
        data["val_ids"],
        data["val_starts"][: (BATCH_SIZE if self_test else VAL_WINDOWS)],
        core,
        device,
    )
    del base_model, base_probe, base_model_opt, base_probe_opt
    gc.collect()
    torch.cuda.empty_cache()

    if self_test:
        data = dict(data)
        data["val_starts"] = data["val_starts"][:BATCH_SIZE]
    main = train_arm("main", core, payload, data, device, global_started, max_windows)
    control = train_arm("control", core, payload, data, device, global_started, max_windows)

    main_eval = main["evaluation"]
    control_eval = control["evaluation"]
    q3_main_control = float(np.mean(main["q3"] != control["q3"]))
    comparison = {
        "main_model_bpc_gain_vs_base": float(baseline["model_bpc"] - main_eval["model_bpc"]),
        "main_probe_bpc_gain_vs_base": float(baseline["probe_bpc"] - main_eval["probe_bpc"]),
        "main_model_bpc_gain_vs_control": float(control_eval["model_bpc"] - main_eval["model_bpc"]),
        "main_probe_bpc_gain_vs_control": float(control_eval["probe_bpc"] - main_eval["probe_bpc"]),
        "main_model_accuracy_delta_vs_base": float(main_eval["model_accuracy"] - baseline["model_accuracy"]),
        "main_probe_accuracy_delta_vs_base": float(main_eval["probe_accuracy"] - baseline["probe_accuracy"]),
        "main_model_argmax_change_vs_base": float(np.mean(main_eval["model_predictions"] != baseline["model_predictions"])),
        "main_control_model_argmax_change": float(np.mean(main_eval["model_predictions"] != control_eval["model_predictions"])),
        "main_q3_change_rate": main["q3_change_rate"],
        "control_q3_change_rate": control["q3_change_rate"],
        "main_control_q3_difference_rate": q3_main_control,
        "model_window_main_vs_base": paired_net_win(main_eval["model_window_bpc"], baseline["model_window_bpc"]),
        "model_window_main_vs_control": paired_net_win(main_eval["model_window_bpc"], control_eval["model_window_bpc"]),
        "probe_window_main_vs_base": paired_net_win(main_eval["probe_window_bpc"], baseline["probe_window_bpc"]),
        "probe_window_main_vs_control": paired_net_win(main_eval["probe_window_bpc"], control_eval["probe_window_bpc"]),
    }
    elapsed = time.perf_counter() - global_started
    gates = {
        "strict_checkpoint_vocab_optimizer": True,
        "data_oov_zero": data["audit"]["train_oov"] == 0 and data["audit"]["validation_oov"] == 0,
        "data_disjoint": data["audit"]["train_prior_100m_overlap"] == 0 and data["audit"]["train_validation_overlap"] == 0,
        "two_arm_tokens_under_1m": data["audit"]["two_arm_next_tokens"] < 1_000_000,
        "main_q3_change_ge_0_1pct": comparison["main_q3_change_rate"] >= 0.001,
        "main_control_q3_difference_ge_0_1pct": q3_main_control >= 0.001,
        "main_argmax_change_ge_1pct": comparison["main_model_argmax_change_vs_base"] >= 0.01,
        "main_control_argmax_change_ge_1pct": comparison["main_control_model_argmax_change"] >= 0.01,
        "main_model_bpc_better_than_base_and_control": comparison["main_model_bpc_gain_vs_base"] > 0.0 and comparison["main_model_bpc_gain_vs_control"] > 0.0,
        "main_probe_bpc_better_than_base_and_control": comparison["main_probe_bpc_gain_vs_base"] > 0.0 and comparison["main_probe_bpc_gain_vs_control"] > 0.0,
        "model_window_net_win_ge_20pp_both": comparison["model_window_main_vs_base"]["net_win_pp"] >= 20.0 and comparison["model_window_main_vs_control"]["net_win_pp"] >= 20.0,
        "probe_window_net_win_ge_20pp_both": comparison["probe_window_main_vs_base"]["net_win_pp"] >= 20.0 and comparison["probe_window_main_vs_control"]["net_win_pp"] >= 20.0,
        "model_accuracy_not_worse": comparison["main_model_accuracy_delta_vs_base"] >= 0.0,
        "deadline_le_600s": elapsed <= DEADLINE_SECONDS,
    }
    verdict = "SELF_TEST_PASS" if self_test else (
        "GLIM3_430P_200M_COLAB_GATE_PASS" if all(gates.values())
        else "GLIM3_430P_200M_COLAB_GATE_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "self_test": self_test,
        "registration": {
            "code_sha256": sha256_file(Path(__file__)),
            "card_sha256": sha256_file(CARD_PATH),
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "corpus_path": str(CORPUS_PATH),
            "constants": {
                "train_source": [TRAIN_SOURCE_START, TRAIN_SOURCE_END],
                "train_windows": TRAIN_WINDOWS,
                "validation_source": [VAL_SOURCE_START, VAL_SOURCE_END],
                "validation_windows": VAL_WINDOWS,
                "batch_size": BATCH_SIZE,
                "evaluation_batch_size": EVAL_BATCH_SIZE,
                "effective_batch_size": EFFECTIVE_BATCH_SIZE,
                "accumulation_steps": ACCUMULATION_STEPS,
                "deadline_seconds": DEADLINE_SECONDS,
            },
        },
        "device": {
            "name": torch.cuda.get_device_name(0),
            "amp_dtype": str(core.AMP_DTYPE),
            "peak_gib": float(torch.cuda.max_memory_allocated() / (1024 ** 3)),
        },
        "data_audit": data["audit"],
        "baseline": strip_eval(baseline),
        "main": {key: value for key, value in main.items() if key not in {"q3", "evaluation"}},
        "control": {key: value for key, value in control.items() if key not in {"q3", "evaluation"}},
        "main_evaluation": strip_eval(main_eval),
        "control_evaluation": strip_eval(control_eval),
        "comparison": comparison,
        "gates": gates,
        "elapsed_seconds": float(elapsed),
        "official_score_before": {"learning": 58, "inference": 66, "output": 38},
        "official_score_after": {"learning": 58, "inference": 66, "output": 38},
    }
    del main["q3"], control["q3"], initial_q3
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if not args.self_test:
        atomic_json(RESULT_PATH, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=lambda x: x.tolist()))


if __name__ == "__main__":
    main()
