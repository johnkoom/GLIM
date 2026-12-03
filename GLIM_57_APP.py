#!/usr/bin/env python3
"""GLIM57A와 GLIM50 기준선을 동일 조건으로 비교하는 웹앱."""

from __future__ import annotations

import argparse
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import torch

import GLIM_56_APP as ui56
import GLIM_57A_LAST_MLP_LINK_GATE_LOCAL as e
from GLIM_50_GENERATE_LOCAL import load_checkpoint, verify_full_step


HTML = (
    ui56.HTML.replace("GLIM56", "GLIM57")
    .replace("GLIM56A 3박 연결혼합", "GLIM57A 마지막 MLP 연결문")
)


class Runtime:
    def __init__(self, checkpoint: Path, sidecar: Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        (
            self.model,
            self.metadata,
            self.char_to_id,
            self.id_to_char,
        ) = load_checkpoint(checkpoint, self.device)
        self.verification = verify_full_step(
            self.model, len(self.id_to_char), self.device
        )
        payload = torch.load(sidecar, map_location="cpu", weights_only=False)
        if payload.get("experiment_name") != e.EXPERIMENT_NAME:
            raise AssertionError("GLIM57A sidecar identity mismatch")
        if payload.get("checkpoint_sha256") != e.EXPECTED_CHECKPOINT_SHA256:
            raise AssertionError("GLIM57A source checkpoint mismatch")
        self.baseline = e.LastMLPLinkGate().to(self.device).eval()
        self.candidate = e.load_gate(
            payload["gate_state_dict"], self.device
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
        max_new = min(512, max(1, int(request.get("max_new", 128))))
        temperature = min(2.0, max(0.05, float(request.get("temperature", 0.8))))
        top_k = min(len(self.id_to_char), max(1, int(request.get("top_k", 40))))
        seed = int(request.get("seed", 21000))
        gate = self.baseline if variant == "baseline" else self.candidate
        started = time.perf_counter()
        with self.lock:
            continuation = e.generate_with_gate(
                self.model,
                gate,
                prompt,
                self.char_to_id,
                self.id_to_char,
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


def make_handler(runtime: Runtime):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format_string, *args):
            print(f"[HTTP] {self.address_string()} {format_string % args}")

        def send_bytes(self, body: bytes, content_type: str, status=HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value: dict, status=HTTPStatus.OK):
            self.send_bytes(
                json.dumps(value, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
                status,
            )

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self.send_bytes(HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/health":
                self.send_json({"ok": True, "model": e.EXPERIMENT_NAME})
            elif path == "/api/metadata":
                self.send_json(
                    {
                        "model": e.EXPERIMENT_NAME,
                        "device": str(runtime.device),
                        "sidecar": runtime.sidecar_name,
                        "argmax_mismatch": runtime.verification["argmax_mismatch"],
                    }
                )
            else:
                self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            if urlparse(self.path).path != "/api/generate":
                self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                request = json.loads(self.rfile.read(length).decode("utf-8"))
                self.send_json(runtime.run(request))
            except Exception as error:
                self.send_json(
                    {"error": f"{type(error).__name__}: {error}"},
                    HTTPStatus.BAD_REQUEST,
                )

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument(
        "--sidecar", default="glim_57a_last_mlp_link_gate_sidecar.pt"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    runtime = Runtime(Path(args.checkpoint).resolve(), Path(args.sidecar).resolve())
    print(
        f"[MODEL] {e.EXPERIMENT_NAME} device={runtime.device} "
        f"argmax-mismatch={runtime.verification['argmax_mismatch']:.3e}"
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"[URL] http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
