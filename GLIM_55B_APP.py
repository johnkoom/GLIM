#!/usr/bin/env python3
"""GLIM55B와 원본 GLIM50을 동일 조건으로 생성 비교하는 로컬 웹앱."""

from __future__ import annotations

import argparse
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import torch

import GLIM_58_APP as ui
import GLIM_55B_NATURAL_LEDGER_HIDDEN_FEEDBACK_LOCAL as experiment
from GLIM_50_GENERATE_LOCAL import load_checkpoint, verify_full_step


ui.HTML = (
    ui.HTML.replace("GLIM58", "GLIM55B")
    .replace("사건변화 쓰기문", "자연문 연결장부 숨은상태 되먹임")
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
        if payload.get("experiment_name") != experiment.EXPERIMENT_NAME:
            raise AssertionError("GLIM55B sidecar identity mismatch")
        if (
            payload.get("checkpoint_sha256")
            != experiment.EXPECTED_CHECKPOINT_SHA256
        ):
            raise AssertionError("GLIM55B source checkpoint mismatch")
        self.ledger = dict(payload["ledger"])
        self.lengths = tuple(payload["fragment_lengths"])
        self.score_scale = float(payload["score_scale"])
        self.baseline = experiment.LedgerFeedback().to(
            self.device
        ).eval()
        self.candidate = experiment.load_feedback(
            payload["feedback_state_dict"], self.device
        )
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
        max_new = min(
            512, max(1, int(request.get("max_new", 128)))
        )
        temperature = min(
            2.0, max(0.05, float(request.get("temperature", 0.8)))
        )
        top_k = min(
            len(self.id_to_char),
            max(1, int(request.get("top_k", 40))),
        )
        seed = int(request.get("seed", 21000))
        feedback = (
            self.baseline if variant == "baseline" else self.candidate
        )
        started = time.perf_counter()
        with self.lock:
            continuation = experiment.generate_with_feedback(
                self.model,
                feedback,
                prompt,
                self.char_to_id,
                self.id_to_char,
                self.ledger,
                self.lengths,
                self.score_scale,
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
        default="glim_55b_natural_ledger_hidden_feedback_sidecar.pt",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    runtime = Runtime(
        Path(args.checkpoint).resolve(),
        Path(args.sidecar).resolve(),
    )
    print(
        f"[MODEL] {experiment.EXPERIMENT_NAME} "
        f"device={runtime.device} "
        f"argmax-mismatch={runtime.verification['argmax_mismatch']:.3e}"
    )
    server = ThreadingHTTPServer(
        (args.host, args.port), ui.make_handler(runtime)
    )
    print(f"[URL] http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
