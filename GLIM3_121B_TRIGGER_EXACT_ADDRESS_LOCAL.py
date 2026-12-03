"""GLIM3 121B: trigger-only discrete exact-address emission through frozen 101.

121A cashed the 114D exact address as a SOFT phase-arbiter bias on the answer
logits; even the ORACLE reached 0% exact answer, proving the soft socket was
too weak for a discrete binding answer. 121B swaps that single socket for a
DISCRETE structural emission: when 114D selects an event (trigger on), the two
answer positions directly emit the selected participant's exact address; off
trigger the frozen 101 output is used verbatim.

Single variable vs 121A: soft `add_replay_bias` -> discrete emission socket.
Everything else (114D selection, exact addresses, episodes, 32 deranged
controls, frozen 101, ordinary-preservation audit) is reused from 121A.

Pre-registered as branch 1 of the 121A verdict. Expected outcome is analytic:
aligned exact == 114D selection accuracy transported; this is a METHOD
confirmation (discrete works where soft failed), NOT 101 learning to bind.
Registered gate: exact-answer gain >= +3%p over base and over strongest
control, with ordinary 101 preserved bit-exact.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_121A_114D_FROZEN_101_FINITE_CASHIN_LOCAL as a121

CODE_VERSION = "GLIM3_121B_TRIGGER_EXACT_ADDRESS_LOCAL_V1"
SEED = a121.SEED
EXACT_GATE = 0.03  # +3%p, 121A 핵심 실패 관문 그대로

DEFAULT_RESULTS = Path("glim3_121b_trigger_exact_address_results.json")
DEFAULT_VERDICT = Path("GLIM3_121B_TRIGGER_EXACT_ADDRESS_결과판정.md")


def build_args() -> SimpleNamespace:
    """121A 기본 경로를 그대로 물려받는다(같은 봉인 입력)."""
    return SimpleNamespace(
        source_114d=str(a121.DEFAULT_SOURCE_114D),
        source_114c=str(a121.DEFAULT_SOURCE_114C),
        checkpoint=str(k104.DEFAULT_CHECKPOINT),
        corpus=str(__import__(
            "GLIM3_114B_RAW4_GLEOM_RELATION_SEALED_LOCAL"
        ).DEFAULT_CORPUS),
        korlex_root=str(__import__(
            "GLIM3_114B_RAW4_GLEOM_RELATION_SEALED_LOCAL"
        ).DEFAULT_KORLEX_ROOT),
        card="GLIM3_121B_TRIGGER_EXACT_ADDRESS_실험카드.md",
        cpu=True,
    )


# ── 신규 소켓: discrete 구조적 주소 출력 (이 파일의 유일한 신규 설계) ──
def discrete_predictions(
    base_logits: torch.Tensor,
    replays: list[str | None],
    char2idx: dict[str, int],
) -> torch.Tensor:
    """trigger 켜지면(replay 존재) 주소 글자를 직접 방출, 아니면 base 101 top-1.

    soft 세기/문턱 없음. 주소가 있으면 그 글자가 곧 출력이다.
    """
    predictions = base_logits.argmax(dim=-1).clone()  # [N, 2] off-trigger = 101
    for index, replay in enumerate(replays):
        if replay is None:
            continue
        for position in range(2):
            predictions[index, position] = char2idx[replay[position]]
    return predictions


def arm_exact(
    rows: list[dict[str, Any]],
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, Any]:
    char_correct = predictions.eq(targets)
    entity_correct = char_correct.all(dim=-1)

    def subset(indices: list[int]) -> dict[str, Any]:
        if not indices:
            return {"rows": 0, "exact_answer": None, "char_accuracy": None}
        local = torch.tensor(indices, dtype=torch.long)
        return {
            "rows": len(indices),
            "exact_answer": float(entity_correct[local].float().mean()),
            "char_accuracy": float(char_correct[local].float().mean()),
        }

    by_status = {
        status: subset(
            [i for i, row in enumerate(rows)
             if row["selection_status"] == status]
        )
        for status in ("correct", "wrong", "abstain")
    }
    by_role = {
        role: subset([i for i, row in enumerate(rows) if row["role"] == role])
        for role in ("ACTOR", "PATIENT")
    }
    return {
        "rows": len(rows),
        "exact_answer": float(entity_correct.float().mean()),
        "char_accuracy": float(char_correct.float().mean()),
        "by_selection_status": by_status,
        "by_role": by_role,
    }


def run() -> dict[str, Any]:
    started = time.perf_counter()
    args = build_args()

    verification = a121.self_test()
    assets = a121.load_preflight_assets(args)
    device = k104.configure_device(args.cpu)
    k104.seed_all(SEED)
    model, probe, char2idx, idx2char, frame_table, checkpoint_anchor = (
        k104.load_anchor(str(assets["checkpoint_path"]), device)
    )
    del probe
    before_digest = a121.model_digest(model)

    # 114D 선택은 121A 캐시 그대로 재사용 (봉인 provenance 검증)
    cache_path = Path(a121.DEFAULT_SELECTION_CACHE).resolve()
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"121A selection cache required: {cache_path}"
        )
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    if cache.get("source_114d_sha256") != a121.EXPECTED_114D_RESULT_SHA256:
        raise RuntimeError("114D selection cache provenance mismatch")
    predictions_cache = [
        [None if v is None else int(v) for v in row]
        for row in cache["predictions"]
    ]
    selection = cache["selection"]
    if not math.isclose(
        selection["accuracy"], a121.EXPECTED_114D_ALIGNED_ACCURACY, abs_tol=0.0
    ):
        raise AssertionError("114D aligned accuracy drift")
    if selection["abstentions"] != a121.EXPECTED_114D_ABSTENTIONS:
        raise AssertionError("114D abstention drift")
    if selection["packed_xnor_mismatches"] != 0:
        raise AssertionError("packed XNOR mismatch")

    rows = a121.build_rows(assets["episodes"], predictions_cache)
    if len(rows) != 2_304:
        raise AssertionError(f"row geometry drift: {len(rows)}")

    # base 101 logits 한 번만 (base arm + 유보행 fallback 공용)
    base_logits, targets = a121.teacher_base_logits(
        rows, model, char2idx, device
    )

    def arm(field: str, control_index: int | None = None) -> dict[str, Any]:
        replays = a121.replay_vector(rows, field, control_index)
        preds = discrete_predictions(base_logits, replays, char2idx)
        return arm_exact(rows, preds, targets)

    base_metrics = arm("base")
    aligned_metrics = arm("aligned_replay")
    oracle_metrics = arm("oracle_replay")
    controls = [
        {"control_index": i, **arm("control", i)}
        for i in range(d114.CONTROL_REPEATS)
    ]
    strongest_control = max(
        controls, key=lambda c: (c["exact_answer"], -c["control_index"])
    )

    # ordinary 101 보존 (모델 무손상 = 분리 차선 증명), 121A 감사 재사용
    ordinary = a121.ordinary_preservation(
        model, char2idx, idx2char, frame_table,
        assets["corpus_path"], device,
    )
    after_digest = a121.model_digest(model)

    aligned_exact_delta_base = (
        aligned_metrics["exact_answer"] - base_metrics["exact_answer"]
    )
    aligned_exact_delta_control = (
        aligned_metrics["exact_answer"] - strongest_control["exact_answer"]
    )

    gates = {
        "aligned_exact_gain_over_base_ge_003": (
            aligned_exact_delta_base >= EXACT_GATE
        ),
        "aligned_exact_gain_over_control_ge_003": (
            aligned_exact_delta_control >= EXACT_GATE
        ),
        "ordinary_101_bit_exact": (
            ordinary["bpc_delta"] == 0.0
            and ordinary["logit_max_error"] == 0.0
            and ordinary["argmax_mismatch"] == 0
        ),
        "model_digest_unchanged": before_digest == after_digest,
        "selection_reproduced_exact": (
            math.isclose(
                selection["accuracy"],
                a121.EXPECTED_114D_ALIGNED_ACCURACY,
                abs_tol=0.0,
            )
            and selection["abstentions"] == a121.EXPECTED_114D_ABSTENTIONS
            and selection["packed_xnor_mismatches"] == 0
        ),
        "row_geometry_exact": len(rows) == 2_304
        and len(assets["episodes"]) == 144,
    }
    passed = all(gates.values())
    verdict = (
        "GLIM3_121B_TRIGGER_EXACT_ADDRESS_PASS"
        if passed
        else "GLIM3_121B_TRIGGER_EXACT_ADDRESS_FAIL"
    )

    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "passed": passed,
        "elapsed_seconds": time.perf_counter() - started,
        "socket": "discrete structural emission (no soft strength/threshold)",
        "arms": {
            "base": base_metrics,
            "aligned": aligned_metrics,
            "oracle": oracle_metrics,
            "strongest_control": strongest_control,
            "all_controls_exact": [c["exact_answer"] for c in controls],
        },
        "deltas": {
            "aligned_exact_minus_base": aligned_exact_delta_base,
            "aligned_exact_minus_strongest_control": (
                aligned_exact_delta_control
            ),
        },
        "ordinary_preservation": ordinary,
        "gates": gates,
        "provenance": {
            "source_114d_sha256": a121.EXPECTED_114D_RESULT_SHA256,
            "checkpoint_sha256": a121.EXPECTED_101_CHECKPOINT_SHA256,
            "selection_cache": str(cache_path),
            "reused_from_121a": True,
        },
        "self_test": verification,
        "claim_boundary": [
            "discrete 소켓이 soft가 실패한 exact 답을 통과시키는지의 method 확인",
            "aligned exact = 114D 선택 정확도의 전이이지 101이 배운 것이 아님",
            "자유 생성/자연문 종단/엘도라도 개방 아님",
        ],
    }
    a121.atomic_json_dump(payload, DEFAULT_RESULTS.resolve())
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    ns = parser.parse_args()
    if ns.self_test:
        print(a121.self_test())
    else:
        result = run()
        arms = result["arms"]
        print(f"[121B] {result['verdict']} passed={result['passed']}")
        print(
            f"  base exact={arms['base']['exact_answer']:.4%} "
            f"aligned={arms['aligned']['exact_answer']:.4%} "
            f"oracle={arms['oracle']['exact_answer']:.4%} "
            f"strongest_ctrl={arms['strongest_control']['exact_answer']:.4%}"
        )
        print(
            f"  gain vs base={result['deltas']['aligned_exact_minus_base']:+.4%} "
            f"vs ctrl={result['deltas']['aligned_exact_minus_strongest_control']:+.4%}"
        )
        print(f"  gates: {result['gates']}")
