#!/usr/bin/env python3
"""GLIM3 316P: 무손실 CCTC 선택을 문맥조건 역할조립 상태에 증류한다."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path

import numpy as np
import torch

import GLIM3_315P_CCTC_LOSSLESS_SELECTION_GLYPH_OUTPUT_DISTILLATION as g315p


g312 = g315p.g312
g310 = g312.g310
카드 = Path("GLIM3_316P_CCTC무손실선택_문맥역할상태증류카드.md")
결과 = Path("glim3_316p_cctc_lossless_selection_context_role_distillation_results.json")
체크포인트출력 = Path("glim3_316p_cctc_lossless_selection_context_role.pt")
코드버전 = "GLIM3_316P_CCTC_LOSSLESS_SELECTION_CONTEXT_ROLE_DISTILLATION_V1"


class 역할상태:
    def __init__(self, weight, bias):
        self.weight = weight.detach().cpu().clone()
        self.bias = None if bias is None else bias.detach().cpu().clone()

    def to(self, device):
        moved = object.__new__(역할상태)
        moved.weight = self.weight.to(device)
        moved.bias = None if self.bias is None else self.bias.to(device)
        return moved


class 역할복사손잡이:
    def __init__(self, role):
        self.role = role

    def copy_(self, state):
        self.role.weight.copy_(state.weight)
        if self.role.bias is not None and state.bias is not None:
            self.role.bias.copy_(state.bias)
        return self


def 저장용역할손잡이(model):
    return 역할복사손잡이(model.context_layers[-1].role_projection)


def 학습팔(name, events, device):
    g312.k104.seed_all(g315p.씨앗)
    model, probe, char2idx, idx2char, frame_table, anchor = g312.k104.load_anchor(
        str(g312.k104.DEFAULT_CHECKPOINT), device
    )
    del probe, frame_table
    role = g310.학습대상켜기(model)
    frozen_before = g310.매개변수해시(model, include_role=False)
    role_before = g310.매개변수해시(model, include_role=True)
    signs_before = torch.sign(role.weight.detach()).cpu().numpy()
    optimizer = torch.optim.AdamW(
        role.parameters(), lr=g312.학습률, weight_decay=g312.감쇠
    )
    order = np.random.default_rng(g315p.씨앗 + 20).permutation(len(events))
    frame_cache = {}
    semantic_history = []
    char_history = []
    first_gradient = 0.0
    model.train()
    for start in range(0, len(order), g312.묶음):
        local = [events[int(index)] for index in order[start:start + g312.묶음]]
        optimizer.zero_grad(set_to_none=True)
        char_loss, semantic_loss = g315p.증류묶음손실(
            model, local, char2idx, device, frame_cache, name
        )
        if name != "글자전용" and first_gradient == 0.0:
            gradients = torch.autograd.grad(
                semantic_loss, tuple(role.parameters()), retain_graph=True,
                allow_unused=True,
            )
            first_gradient = float(sum(
                gradient.detach().abs().sum().item()
                for gradient in gradients if gradient is not None
            ))
        loss = char_loss + semantic_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name} 비유한 증류손실")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(role.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for parameter in role.parameters():
                parameter.clamp_(-1, 1)
        char_history.append(float(char_loss.detach().cpu()))
        if name != "글자전용":
            semantic_history.append(float(semantic_loss.detach().cpu()))

    model.eval()
    signs_after = torch.sign(role.weight.detach()).cpu().numpy()
    tenth = max(1, len(semantic_history) // 10)
    audit = {
        "events": len(events),
        "steps": math.ceil(len(events) / g312.묶음),
        "backward_calls": math.ceil(len(events) / g312.묶음),
        "optimizer_steps": math.ceil(len(events) / g312.묶음),
        "semantic_enabled": name != "글자전용",
        "first_semantic_gradient_l1": first_gradient,
        "semantic_loss_first_10pct": (
            float(np.mean(semantic_history[:tenth])) if semantic_history else None
        ),
        "semantic_loss_last_10pct": (
            float(np.mean(semantic_history[-tenth:])) if semantic_history else None
        ),
        "char_loss_mean": float(np.mean(char_history)),
        "selected_sign_change_rate": float(np.mean(signs_before != signs_after)),
        "selected_digest_before": role_before,
        "selected_digest_after": g310.매개변수해시(model, include_role=True),
        "frozen_digest_before": frozen_before,
        "frozen_digest_after": g310.매개변수해시(model, include_role=False),
        "trained_parameter_count": sum(parameter.numel() for parameter in role.parameters()),
        "anchor": anchor,
    }
    state = 역할상태(role.weight, role.bias)
    return model, char2idx, idx2char, audit, state


def 실행():
    original = {
        "카드": g315p.카드,
        "결과": g315p.결과,
        "체크포인트출력": g315p.체크포인트출력,
        "학습팔": g315p.학습팔,
        "저장선택": g315p.g313.학습대상켜기,
    }
    g315p.카드 = 카드
    g315p.결과 = 결과
    g315p.체크포인트출력 = 체크포인트출력
    g315p.학습팔 = 학습팔
    g315p.g313.학습대상켜기 = 저장용역할손잡이
    try:
        payload = g315p.실행()
    finally:
        g315p.카드 = original["카드"]
        g315p.결과 = original["결과"]
        g315p.체크포인트출력 = original["체크포인트출력"]
        g315p.학습팔 = original["학습팔"]
        g315p.g313.학습대상켜기 = original["저장선택"]

    passed = all(payload["mechanism_gates"].values()) and all(
        payload["performance_gates"].values()
    )
    payload["code_version"] = 코드버전
    payload["verdict"] = (
        "GLIM3_316P_CCTC_LOSSLESS_SELECTION_CONTEXT_ROLE_DISTILLATION_PREFLIGHT_PASS"
        if passed else
        "GLIM3_316P_CCTC_LOSSLESS_SELECTION_CONTEXT_ROLE_DISTILLATION_PREFLIGHT_FAIL"
    )
    payload["configuration"]["trained_parameters"] = (
        "context_layers.5.role_projection weight+bias only"
    )
    payload["configuration"]["trained_parameter_count"] = payload["learning"]["주력"][
        "trained_parameter_count"
    ]
    payload["provenance"]["card_sha256"] = g310.파일해시(카드)
    payload["provenance"]["code_sha256"] = g310.파일해시(Path(__file__))
    payload["audit"]["checkpoint_written"] = str(체크포인트출력) if passed else None
    payload["claim_boundary"] = [
        "역전파·AdamW와 CCTC 자기교사를 쓴 증류발판이며 최종 무역전파 학습으로 주장하지 않는다.",
        "외부 3,213/787 축소캐시이며 전체코퍼스·전역논리·packed-XNOR를 증명하지 않는다.",
    ]
    if passed and 체크포인트출력.exists():
        saved = torch.load(체크포인트출력, map_location="cpu", weights_only=False)
        saved["metadata"]["code_version"] = 코드버전
        torch.save(saved, 체크포인트출력)
    g312.g307.원자저장(payload, 결과)
    gc.collect()
    return payload


if __name__ == "__main__":
    result = 실행()
    print(json.dumps({
        "verdict": result["verdict"],
        "configuration": result["configuration"],
        "accuracy_percent": result["accuracy_percent"],
        "strongest_control": result["strongest_control"],
        "choice_difference_rates": result["choice_difference_rates"],
        "bpc": result["bpc"],
        "generation": result["generation"],
        "mechanism_gates": result["mechanism_gates"],
        "performance_gates": result["performance_gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, default=g312.g306.json기본))
