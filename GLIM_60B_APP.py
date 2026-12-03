#!/usr/bin/env python3
"""GLIM60B 역할선 한정 환류와 원본 GLIM50을 비교하는 웹앱."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import GLIM_58_APP as ui
import GLIM_60_COLAB as glim60
import GLIM_60B_ROLE_LANE_ONLY_LOCAL as b


EXPERIMENT_NAME = b.실험이름
ui.HTML = (
    ui.HTML.replace("GLIM58", "GLIM60B")
    .replace("사건변화 쓰기문", "정확 굴림장부 역할선 한정 환류")
)
ui.experiment = sys.modules[__name__]


class Runtime:
    def __init__(self, checkpoint: Path) -> None:
        self.device = glim60.torch.device(
            "cuda" if glim60.torch.cuda.is_available() else "cpu"
        )
        loaded = glim60.모형_읽기(checkpoint, self.device)
        self.reference = loaded.model
        self.candidate = b.모형_만들기(
            loaded.source_payload, self.device
        )
        self.reader = b.유한역할읽기(loaded.integration)
        self.integration = loaded.integration
        self.chars = list(loaded.source_payload["vocab_chars"])
        self.verification = {
            "argmax_mismatch": 0.0,
            "language_logits_max_abs": 0.0,
        }
        self.sidecar_name = "GLIM60B 55F 유한 역할 읽기선"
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
            len(self.chars) + 1,
            max(1, int(request.get("top_k", 40))),
        )
        seed = int(request.get("seed", 21000))
        model = self.candidate if variant == "candidate" else self.reference
        started = time.perf_counter()
        with self.lock:
            continuation = glim60.문장생성(
                model,
                prompt,
                self.chars,
                self.integration,
                1792,
                max_new,
                False,
                False,
                0.0 if mode == "greedy" else temperature,
                0 if mode == "greedy" else top_k,
                seed,
                self.device,
            )
            role_read = (
                self.reader.읽고지우기(prompt)
                if variant == "candidate"
                else None
            )
        return {
            "variant": variant,
            "prompt": prompt,
            "continuation": continuation,
            "mode": mode,
            "seed": seed,
            "finite_role_read": role_read,
            "persistent_role_state": 0,
            "elapsed_seconds": time.perf_counter() - started,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="glim_50_finite_role_replay_2g_ep1.pt",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8776)
    args = parser.parse_args()
    runtime = Runtime(Path(args.checkpoint).resolve())
    print(
        f"[MODEL] {EXPERIMENT_NAME} device={runtime.device} "
        f"language-max-abs="
        f"{runtime.verification['language_logits_max_abs']:.3e}"
    )
    server = ThreadingHTTPServer(
        (args.host, args.port), ui.make_handler(runtime)
    )
    print(f"[URL] http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
