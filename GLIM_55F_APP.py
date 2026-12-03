#!/usr/bin/env python3
"""GLIM55F 정확 굴림 장부 완전체와 GLIM50을 비교하는 웹앱."""

from __future__ import annotations

import argparse
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import torch

import GLIM_58_APP as ui
import GLIM_55E_ROLLING_LEDGER_SCALE_COMPRESSION_LOCAL as experiment
from GLIM_50_GENERATE_LOCAL import load_checkpoint, verify_full_step
from GLIM_55F_EXACT_ROLLING_LEDGER_LOCAL import (
    EXPERIMENT_NAME,
    ExactRollingLedgerScanner,
)


experiment.EXPERIMENT_NAME = EXPERIMENT_NAME
experiment.RollingLedgerScanner = ExactRollingLedgerScanner
ui.HTML = (
    ui.HTML.replace("GLIM58", "GLIM55F")
    .replace("사건변화 쓰기문", "사건변화 쓰기문 + 정확 굴림 연결장부")
)
ui.experiment = experiment


class Runtime:
    def __init__(self, checkpoint: Path, sidecar: Path) -> None:
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        (
            self.model,
            self.metadata,
            self.char_to_id,
            self.id_to_char,
        ) = load_checkpoint(checkpoint, self.device)
        self.model.float().eval()
        self.verification = verify_full_step(
            self.model, len(self.id_to_char), self.device
        )
        payload = torch.load(
            sidecar, map_location="cpu", weights_only=False
        )
        if payload.get("experiment_name") != EXPERIMENT_NAME:
            raise AssertionError("GLIM55F sidecar identity mismatch")
        if (
            payload.get("checkpoint_sha256")
            != experiment.EXPECTED_CHECKPOINT_SHA256
        ):
            raise AssertionError("GLIM55F source checkpoint mismatch")
        raw_stats = payload["event_change_stats"]
        self.event_stats = experiment.d.event58.ChangeStats(
            mean=float(raw_stats["mean"]),
            std=float(raw_stats["std"]),
        )
        self.event_off = experiment.d.event58.EventWriteGate().to(
            self.device
        ).eval()
        self.event_on = experiment.d.event58.load_gate(
            payload["event_gate_state_dict"], self.device
        )
        self.feedback_off = experiment.d.ledger_b.LedgerFeedback().to(
            self.device
        ).eval()
        self.feedback_on = experiment.d.ledger_b.load_feedback(
            payload["ledger_feedback_state_dict"], self.device
        )
        self.ledger = dict(payload["ledger"])
        self.lengths = tuple(payload["fragment_lengths"])
        self.span = int(payload["ledger_span"])
        self.ledger_scale = float(payload["ledger_score_scale"])
        self.sidecar_name = sidecar.name
        self.lock = threading.Lock()

    def run(self, request: dict) -> dict:
        prompt = request.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("시작 문장이 비어 있어")
        variant = request.get("variant", "baseline")
        if variant not in {"baseline", "candidate"}:
            raise ValueError("지원하지 않는 몸체야")
        mode = request.get("mode", "sample")
        if mode not in {"sample", "greedy"}:
            raise ValueError("지원하지 않는 생성법이야")
        max_new = min(512, max(1, int(request.get("max_new", 128))))
        temperature = min(
            2.0, max(0.05, float(request.get("temperature", 0.8)))
        )
        top_k = min(
            len(self.id_to_char),
            max(1, int(request.get("top_k", 40))),
        )
        seed = int(request.get("seed", 21000))
        if variant == "baseline":
            event_gate = self.event_off
            feedback = self.feedback_off
        else:
            event_gate = self.event_on
            feedback = self.feedback_on
        started = time.perf_counter()
        with self.lock:
            continuation = experiment.generate_variant(
                self.model,
                prompt,
                self.char_to_id,
                self.id_to_char,
                event_gate,
                self.event_stats,
                feedback,
                self.ledger,
                self.lengths,
                self.span,
                self.ledger_scale,
                self.device,
                max_new,
                0.0 if mode == "greedy" else temperature,
                0 if mode == "greedy" else top_k,
                seed,
            )
        return {
            "variant": variant,
            "prompt": prompt,
            "continuation": continuation,
            "mode": mode,
            "seed": seed,
            "elapsed_seconds": time.perf_counter() - started,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="glim_50_finite_role_replay_2g_ep1.pt",
    )
    parser.add_argument(
        "--sidecar",
        default="glim_55f_exact_rolling_ledger_sidecar.pt",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8773)
    args = parser.parse_args()
    runtime = Runtime(
        Path(args.checkpoint).resolve(), Path(args.sidecar).resolve()
    )
    print(
        f"[MODEL] {EXPERIMENT_NAME} device={runtime.device} "
        f"argmax-mismatch={runtime.verification['argmax_mismatch']:.3e}"
    )
    server = ThreadingHTTPServer(
        (args.host, args.port), ui.make_handler(runtime)
    )
    print(f"[URL] http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
