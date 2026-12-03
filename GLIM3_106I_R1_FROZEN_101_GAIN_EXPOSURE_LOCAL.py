#!/usr/bin/env python3
"""GLIM3 106I R1: constant-LR correction of frozen-101 gain exposure."""

from __future__ import annotations

import time
from pathlib import Path

import torch

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_106B_END_TO_END_BINARY_MLP_COADAPT_LOCAL as b106
import GLIM3_106H_DYADIC_CHANNEL_GAIN_LOCAL as h106
import GLIM3_106I_FROZEN_101_GAIN_EXPOSURE_LOCAL as base


CODE_VERSION = "GLIM3_106I_R1_FROZEN_101_GAIN_EXPOSURE_LOCAL"
DEFAULT_RESULTS = Path("glim3_106i_r1_frozen_101_gain_exposure_results.json")
CORRECTION_NOTE = Path("GLIM3_106I_R1_수정기록.md")
BASE_CODE_PATH = Path(base.__file__).resolve()


def train_selectors_constant_lr(model, train_ids, schedule, device):
    selectors = h106.gain_selector_parameters(model)
    if not selectors:
        raise AssertionError("candidate has no gain selectors")
    optimizer = torch.optim.AdamW(
        selectors, lr=base.LEARNING_RATE, weight_decay=0.01
    )
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True) if g101.USE_SCALER else None
    )
    history = []
    first_gradient = None
    model.eval()
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for step, starts in enumerate(schedule, start=1):
        x, y = k104.pack_train(
            starts, train_ids, base.TRAIN_SEQ, device
        )
        optimizer.zero_grad(set_to_none=True)
        with k104.autocast_ctx():
            logits = model(x)
            loss = g101.training_cross_entropy(logits, y)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(
                f"non-finite selector loss at step {step}"
            )
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        if step == 1:
            first_gradient = b106.gradient_norm(selectors)
        total_grad = torch.nn.utils.clip_grad_norm_(
            selectors, g101.MAX_GRAD_NORM
        )
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        with torch.no_grad():
            for parameter in selectors:
                parameter.clamp_(-1, 1)
        if step == 1 or step == base.STEPS or step % 25 == 0:
            row = {
                "step": step,
                "ce": float(loss.detach().cpu()),
                "selector_grad_norm": float(
                    torch.as_tensor(total_grad).detach().cpu()
                ),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(row)
            print(
                f"[106I-R1-TRAIN] {step}/{base.STEPS} "
                f"CE={row['ce']:.4f} G={row['selector_grad_norm']:.4f} "
                f"LR={row['lr']:.2e}"
            )
    return {
        "history": history,
        "first_selector_gradient_norm": first_gradient,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_bytes": (
            int(torch.cuda.max_memory_allocated())
            if torch.cuda.is_available()
            else 0
        ),
        "selector_training_parameters": sum(
            parameter.numel() for parameter in selectors
        ),
        "gradient_exposure_characters": (
            base.STEPS * base.BATCH * base.TRAIN_SEQ
        ),
        "body_trainable_parameters": 0,
        "lr_schedule": "constant",
        "learning_rate": base.LEARNING_RATE,
    }


def main():
    wrapper_path = Path(__file__).resolve()
    correction_path = CORRECTION_NOTE.resolve()
    base.train_selectors = train_selectors_constant_lr
    base.CODE_VERSION = CODE_VERSION
    base.DEFAULT_RESULTS = DEFAULT_RESULTS
    base.__file__ = str(wrapper_path)
    args = base.build_parser().parse_args()
    result = base.run(args)
    result["source"]["base_code"] = str(BASE_CODE_PATH)
    result["source"]["base_code_sha256"] = base.sha256_file(BASE_CODE_PATH)
    result["source"]["correction_note"] = str(correction_path)
    result["source"]["correction_note_sha256"] = base.sha256_file(
        correction_path
    )
    result["configuration"]["lr_schedule"] = "constant"
    result["configuration"]["learning_rate"] = base.LEARNING_RATE
    result["supersedes"] = {
        "result": "glim3_106i_frozen_101_gain_exposure_results.json",
        "reason": (
            "original code inherited a 500-step warmup despite a 300-step "
            "constant-LR card; it produced zero hard selector changes"
        ),
    }
    base.atomic_json_dump(result, Path(args.results).resolve())
    print("[106I-R1] constant-LR corrected result atomically sealed")


if __name__ == "__main__":
    main()

