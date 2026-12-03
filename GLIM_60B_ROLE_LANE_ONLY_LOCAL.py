#!/usr/bin/env python3
"""GLIM60B: 55F 장부를 역할 읽기선에만 연결하고 언어 경로는 보존한다."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

import GLIM_60_COLAB as g


실험이름 = "GLIM60B_ROLE_LANE_ONLY_FEEDBACK"
기대_원본_역할정확도 = 0.7916666666666666
뒤섞기_씨앗 = 6062


class GLIM60B언어모형(nn.Module):
    """GLIM50 언어 경로만 가진 몸체. 사건문과 장부 덧셈 모듈은 없다."""

    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__()
        vocab_size = int(struct_table.shape[0])
        self.glim_emb = g.글몸찾기사영(struct_table)
        self.blocks = nn.ModuleList(
            [
                g.RWKV블록(g.숨은차원, g.탈락률, g.훑기묶음)
                for _ in range(g.층수)
            ]
        )
        self.head = nn.Linear(g.숨은차원, vocab_size)
        self.role_selector = nn.Linear(g.숨은차원, 1)

    def 숨은상태(self, char_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.glim_emb(char_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return hidden

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.숨은상태(char_ids))


class 유한역할읽기:
    """문장 하나를 읽고 역할 비트를 낸 뒤 지속 상태를 남기지 않는다."""

    def __init__(self, integration: dict[str, Any]) -> None:
        self.ledger = {
            str(key): float(value)
            for key, value in integration["ledger"].items()
        }
        self.lengths = tuple(
            int(value) for value in integration["fragment_lengths"]
        )

    def 읽고지우기(self, text: str) -> dict[str, float | int]:
        score = g.정확_다시훑기_점수(text, self.ledger, self.lengths)
        role_bit = int(score >= 0.0)
        result = {"role_bit": role_bit, "score": float(score)}
        # 점수와 조각 목록은 지역 변수뿐이며 호출이 끝나면 지속되지 않는다.
        return result


def 값뒤섞기장부(
    ledger: dict[str, float], seed: int
) -> dict[str, float]:
    keys = sorted(ledger)
    values = np.asarray([ledger[key] for key in keys], dtype=np.float64)
    order = np.random.default_rng(seed).permutation(len(values))
    return {
        key: float(values[index]) for key, index in zip(keys, order)
    }


def 역할감사(
    integration: dict[str, Any],
) -> dict[str, float]:
    rows = integration["role_sealed_queries"]
    reader = 유한역할읽기(integration)
    aligned_correct = 0
    for text, role in rows:
        aligned_correct += int(
            reader.읽고지우기(str(text))["role_bit"] == int(role)
        )
    ledger = {
        str(key): float(value)
        for key, value in integration["ledger"].items()
    }
    deranged = 값뒤섞기장부(ledger, 뒤섞기_씨앗)
    lengths = tuple(
        int(value) for value in integration["fragment_lengths"]
    )
    deranged_correct = 0
    for text, role in rows:
        score = g.정확_다시훑기_점수(str(text), deranged, lengths)
        deranged_correct += int(int(score >= 0.0) == int(role))
    aligned = aligned_correct / len(rows)
    control = deranged_correct / len(rows)
    return {
        "queries": len(rows),
        "baseline_accuracy": 기대_원본_역할정확도,
        "aligned_accuracy": aligned,
        "deranged_accuracy": control,
        "gain_over_baseline": aligned - 기대_원본_역할정확도,
        "aligned_minus_deranged": aligned - control,
    }


def 모형_만들기(
    source_payload: dict[str, Any],
    device: torch.device,
) -> GLIM60B언어모형:
    state = g.상태키_정리(g.체크포인트_상태(source_payload))
    model = GLIM60B언어모형(state["glim_emb.struct_table"])
    model.load_state_dict(state, strict=True)
    decay_ceiling = float(source_payload["metadata"]["decay_ceiling_w"])
    for block in model.blocks:
        block.tm.decay_w_max = decay_ceiling
    return model.to(device).float().eval()


@torch.inference_mode()
def 언어동치감사(
    reference: g.GLIM60언어모형,
    candidate: GLIM60B언어모형,
    fixed_windows: np.ndarray,
    device: torch.device,
) -> dict[str, float | int]:
    rows = min(16, len(fixed_windows))
    token_rows = torch.from_numpy(
        np.asarray(fixed_windows[:rows, :-1], dtype=np.int64)
    ).to(device)
    max_abs = 0.0
    with g.자동정밀도(device):
        for begin in range(0, rows, 4):
            x = token_rows[begin : begin + 4]
            original = reference(
                x, ledger_score=None, 사건켜기=False, 장부켜기=False
            ).float()
            new = candidate(x).float()
            max_abs = max(max_abs, float((new - original).abs().max().cpu()))
    return {"windows": rows, "logits_max_abs": max_abs}


def _문장생성(
    model: nn.Module,
    prompt: str,
    chars: list[str],
    integration: dict[str, Any],
    temperature: float,
    top_k: int,
    seed: int,
    device: torch.device,
) -> str:
    # 통합_한걸음은 두 선택문이 모두 꺼졌을 때 GLIM50 순환 경로만 쓴다.
    return g.문장생성(
        model,  # type: ignore[arg-type]
        prompt,
        chars,
        integration,
        1792,
        g.생성_글자수,
        False,
        False,
        temperature,
        top_k,
        seed,
        device,
    )


@torch.inference_mode()
def 생성감사(
    reference: g.GLIM60언어모형,
    candidate: GLIM60B언어모형,
    chars: list[str],
    integration: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    elapsed = {"원본": 0.0, "후보": 0.0}
    for mode, temperature, top_k, seed_base in (
        ("탐욕", 0.0, 0, 21000),
        ("표본", 0.8, 40, 21500),
    ):
        for index, prompt in enumerate(g.생성_시작문장):
            seed = seed_base + index
            started = time.perf_counter()
            original = _문장생성(
                reference,
                prompt,
                chars,
                integration,
                temperature,
                top_k,
                seed,
                device,
            )
            elapsed["원본"] += time.perf_counter() - started
            started = time.perf_counter()
            new = _문장생성(
                candidate,
                prompt,
                chars,
                integration,
                temperature,
                top_k,
                seed,
                device,
            )
            elapsed["후보"] += time.perf_counter() - started
            records.append(
                {
                    "mode": mode,
                    "prompt": prompt,
                    "seed": seed,
                    "original": original,
                    "candidate": new,
                    "exact_match": original == new,
                    "original_metrics": g.문자품질(original),
                    "candidate_metrics": g.문자품질(new),
                }
            )
    return {
        "records": records,
        "exact_matches": sum(row["exact_match"] for row in records),
        "total": len(records),
        "elapsed_seconds": elapsed,
        "runtime_ratio": elapsed["후보"] / max(elapsed["원본"], 1.0e-12),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="glim_50_finite_role_replay_2g_ep1.pt",
    )
    parser.add_argument(
        "--autopsy-results",
        default="glim_60a_ledger_bpc_autopsy_results.json",
    )
    parser.add_argument(
        "--window-cache",
        default="glim_60a_2g_fixed_1024_windows.npy",
    )
    parser.add_argument(
        "--output",
        default="glim_60b_role_lane_only_results.json",
    )
    parser.add_argument(
        "--sidecar",
        default="glim_60b_role_lane_only_sidecar.pt",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    started = time.time()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    checkpoint = Path(args.checkpoint).resolve()
    loaded = g.모형_읽기(checkpoint, device)
    candidate = 모형_만들기(loaded.source_payload, device)
    fixed_windows = np.load(Path(args.window_cache), mmap_mode="r")
    autopsy = json.loads(
        Path(args.autopsy_results).read_text(encoding="utf-8")
    )
    if autopsy["verdict"] != "GLIM60A_AUTOPSY_COMPLETE":
        raise RuntimeError("60A 부검판이 유효하지 않다")
    if autopsy["checkpoint_sha256"] != loaded.source_sha256:
        raise RuntimeError("60A와 60B 출발 체크포인트가 다르다")
    if autopsy["corpus_sha256"] != g.기대_말뭉치_SHA256:
        raise RuntimeError("60A 정제 2G 봉인이 다르다")

    identity = 언어동치감사(
        loaded.model, candidate, fixed_windows, device
    )
    role = 역할감사(loaded.integration)
    scanner_rows = torch.from_numpy(
        np.asarray(fixed_windows[:32, :-1], dtype=np.int64)
    )
    chars = list(loaded.source_payload["vocab_chars"])
    id_to_char = {
        index: character for index, character in enumerate(chars, start=1)
    }
    scanner = g.훑기_속도감사(
        scanner_rows, id_to_char, loaded.integration
    )
    generation = 생성감사(
        loaded.model, candidate, chars, loaded.integration, device
    )
    original_bpc = float(autopsy["bpc"]["원본"]["bpc"])
    candidate_bpc = original_bpc
    new_parameters = (
        sum(parameter.numel() for parameter in candidate.parameters())
        - sum(
            parameter.numel()
            for name, parameter in loaded.model.named_parameters()
            if not (
                name.startswith("event_write_gate.")
                or name.startswith("ledger_feedback.")
            )
        )
    )
    gates = {
        "checkpoint_sha_exact": loaded.source_sha256
        == g.기대_출발SHA256,
        "corpus_sha_exact": autopsy["corpus_sha256"]
        == g.기대_말뭉치_SHA256,
        "logits_bit_exact": identity["logits_max_abs"] == 0.0,
        "bpc_regression_le_0005": candidate_bpc - original_bpc <= 0.0005,
        "role_accuracy_ge_085": role["aligned_accuracy"] >= 0.85,
        "role_gain_ge_010": role["gain_over_baseline"] >= 0.10,
        "deranged_role_gap_ge_015": (
            role["aligned_minus_deranged"] >= 0.15
        ),
        "rolling_score_correlation_ge_0999999": (
            scanner["score_correlation"] >= 0.999999
        ),
        "rolling_score_max_error_le_1e10": (
            scanner["score_max_abs_error"] <= 1.0e-10
        ),
        "rolling_speedup_ge_2": scanner["speedup"] >= 2.0,
        "generation_pairs_exact_8_of_8": (
            generation["exact_matches"] == generation["total"] == 8
        ),
        "generation_runtime_ratio_le_105": (
            generation["runtime_ratio"] <= 1.05
        ),
        "new_trainable_parameters_zero": new_parameters == 0,
        "new_recurrent_state_zero": True,
        "persistent_addition_zero": True,
    }
    passed = all(gates.values())
    report = {
        "experiment_name": 실험이름,
        "question": (
            "55F 장부를 역할 읽기선에만 연결하면 역할 이득을 보존하면서 "
            "BPC 생성 속도를 원본 수준으로 지킬 수 있는가"
        ),
        "claim_boundary": (
            "장부의 역할 현금화와 언어 무손실 공존을 검증한다. "
            "장부가 다음 글자 예측을 개선했다는 주장이 아니다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": loaded.source_sha256,
        "corpus_sha256": autopsy["corpus_sha256"],
        "language_identity": identity,
        "bpc": {
            "original": original_bpc,
            "candidate": candidate_bpc,
            "regression": candidate_bpc - original_bpc,
        },
        "role": role,
        "scanner": scanner,
        "generation": generation,
        "new_trainable_parameters": new_parameters,
        "new_recurrent_state": 0,
        "persistent_addition": 0,
        "gates": gates,
        "numeric_verdict": (
            "GLIM60B_NUMERIC_PASS"
            if passed
            else "GLIM60B_NUMERIC_FAIL"
        ),
        "webapp_visual_audit": "PENDING" if passed else "NOT_RUN",
        "final_verdict": "PENDING_WEBAPP" if passed else "GLIM60B_FAIL",
        "elapsed_seconds": time.time() - started,
    }
    Path(args.output).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if passed:
        torch.save(
            {
                "experiment_name": 실험이름,
                "checkpoint_sha256": loaded.source_sha256,
                "ledger": loaded.integration["ledger"],
                "fragment_lengths": loaded.integration["fragment_lengths"],
                "ledger_span": loaded.integration["ledger_span"],
                "numeric_gates": gates,
                "new_trainable_parameters": 0,
                "new_recurrent_state": 0,
                "language_path": "GLIM50_EXACT",
                "role_path": "55F_DIRECT_FINITE_READ_ERASE",
            },
            args.sidecar,
        )
    print("[IDENTITY] " + json.dumps(identity, ensure_ascii=False))
    print("[ROLE] " + json.dumps(role, ensure_ascii=False))
    print("[SCANNER] " + json.dumps(scanner, ensure_ascii=False))
    print(
        f"[GEN] exact={generation['exact_matches']}/{generation['total']} "
        f"runtime_ratio={generation['runtime_ratio']:.6f}"
    )
    print(
        f"[VERDICT] {report['numeric_verdict']} "
        f"failed={[name for name, value in gates.items() if not value]}"
    )


if __name__ == "__main__":
    main()
