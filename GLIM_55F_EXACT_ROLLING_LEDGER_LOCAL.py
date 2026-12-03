#!/usr/bin/env python3
"""GLIM55F: exact unique-fragment rolling ledger for the GLIM55D assets."""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path
from typing import Sequence

import torch

import GLIM_55A_FINITE_NGRAM_ROLE_EVIDENCE_LEDGER_LOCAL as ledger55
import GLIM_55E_ROLLING_LEDGER_SCALE_COMPRESSION_LOCAL as e


EXPERIMENT_NAME = "GLIM55F_EXACT_UNIQUE_ROLLING_LEDGER"


class ExactRollingLedgerScanner:
    """Maintain the exact unique ledger set of the normalized raw tail."""

    def __init__(
        self,
        ledger: dict[str, float],
        lengths: Sequence[int],
        span: int,
    ) -> None:
        self.ledger = ledger
        self.lengths = tuple(lengths)
        self.span = int(span)
        self.raw_tail: deque[str] = deque()
        self.normalized = ""
        self.counts: dict[str, int] = {}
        self.value_sum = 0.0
        self.hit_count = 0

    def _increment(self, key: str) -> None:
        if key not in self.ledger:
            return
        count = self.counts.get(key, 0)
        if count == 0:
            self.value_sum += self.ledger[key]
            self.hit_count += 1
        self.counts[key] = count + 1

    def _decrement(self, key: str) -> None:
        if key not in self.ledger:
            return
        count = self.counts[key]
        if count == 1:
            del self.counts[key]
            self.value_sum -= self.ledger[key]
            self.hit_count -= 1
        else:
            self.counts[key] = count - 1

    def _remove_left(self) -> None:
        for length in self.lengths:
            if len(self.normalized) >= length:
                self._decrement(f"{length}\t{self.normalized[:length]}")
        self.normalized = self.normalized[1:]

    def _append_right(self, character: str) -> None:
        self.normalized += character
        for length in self.lengths:
            if len(self.normalized) >= length:
                self._increment(f"{length}\t{self.normalized[-length:]}")

    def _move_to(self, target: str) -> None:
        max_overlap = min(len(self.normalized), len(target))
        overlap = 0
        for width in range(max_overlap, -1, -1):
            if self.normalized[len(self.normalized) - width :] == target[:width]:
                overlap = width
                break
        for _ in range(len(self.normalized) - overlap):
            self._remove_left()
        for character in target[overlap:]:
            self._append_right(character)
        if self.normalized != target:
            raise AssertionError("normalized rolling transition diverged")

    def advance(self, character: str) -> float:
        self.raw_tail.append(character)
        if len(self.raw_tail) > self.span:
            self.raw_tail.popleft()
        target = ledger55.normalize_query("".join(self.raw_tail))
        self._move_to(target)
        if self.hit_count == 0:
            return 0.0
        return self.value_sum / math.sqrt(self.hit_count)


def patch_saved_artifacts(
    report: dict,
    output: Path,
    sidecar_path: Path,
) -> None:
    report["experiment_name"] = EXPERIMENT_NAME
    report["question"] = (
        "55D의 고유 조각 정확 장부를 출현 횟수 기반 굴림 장부로 "
        "계산해도 공동 승리와 2배 이상 속도를 보존하는가"
    )
    report["claim_boundary"] = (
        "파이썬 로컬에서 정확 의미와 계산량을 검증했다. GPU 장부의 "
        "실제 2G 처리량은 GLIM60에서 별도 측정한다."
    )
    report["scanner"]["mode"] = "exact_unique_fragment_rolling_24"
    report["numeric_verdict"] = (
        "GLIM55F_NUMERIC_PASS"
        if all(report["gates"].values())
        else "GLIM55F_NUMERIC_FAIL"
    )
    report["source_failed_experiment"] = (
        "GLIM55E_ROLLING_LEDGER_SCALE_COMPRESSION"
    )
    report["webapp_visual_audit"] = "PENDING"
    report["final_verdict"] = "PENDING_WEBAPP"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    payload = torch.load(sidecar_path, map_location="cpu", weights_only=False)
    payload["experiment_name"] = EXPERIMENT_NAME
    payload["source_integration_experiment"] = (
        "GLIM55D_DUAL_ASSET_INDEPENDENT_INTEGRATION"
    )
    payload["source_failed_experiment"] = (
        "GLIM55E_ROLLING_LEDGER_SCALE_COMPRESSION"
    )
    payload["ledger_scanner_mode"] = "exact_unique_fragment_rolling_24"
    torch.save(payload, sidecar_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument("--corpus", default="glim_j_train.jsonl")
    parser.add_argument(
        "--integration-sidecar",
        default="glim_55d_dual_asset_independent_sidecar.pt",
    )
    parser.add_argument(
        "--reference-results",
        default="glim_55d_dual_asset_independent_results.json",
    )
    parser.add_argument(
        "--output",
        default="glim_55f_exact_rolling_ledger_results.json",
    )
    parser.add_argument(
        "--sidecar",
        default="glim_55f_exact_rolling_ledger_sidecar.pt",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    e.RollingLedgerScanner = ExactRollingLedgerScanner
    e.EXPERIMENT_NAME = EXPERIMENT_NAME
    report = e.run(args)
    patch_saved_artifacts(
        report, Path(args.output).resolve(), Path(args.sidecar).resolve()
    )


if __name__ == "__main__":
    main()
