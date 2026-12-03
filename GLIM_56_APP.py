#!/usr/bin/env python3
"""GLIM56A와 정확 GLIM50 기준선을 같은 조건으로 생성 비교하는 웹앱."""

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

import GLIM_56A_FRAME_THREE_BEAT_LINK_MIX_LOCAL as e
from GLIM_50_GENERATE_LOCAL import load_checkpoint, verify_full_step


HTML = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GLIM56 생성 대조실</title>
<style>
body{font-family:system-ui,sans-serif;max-width:900px;margin:28px auto;padding:0 18px;background:#101419;color:#e9edf2}
h1{font-size:24px}fieldset,textarea,input,select,button,pre{border:1px solid #46505c;border-radius:8px}
fieldset{padding:12px;margin:12px 0}textarea{width:100%;box-sizing:border-box;padding:12px;background:#171d24;color:#fff}
.row{display:flex;gap:14px;flex-wrap:wrap;align-items:center}.row label{display:flex;gap:6px;align-items:center}
input,select{background:#171d24;color:#fff;padding:7px}button{padding:10px 18px;background:#e4b84b;color:#211704;font-weight:700}
pre{white-space:pre-wrap;min-height:160px;padding:14px;background:#171d24}.meta{color:#aeb8c4;font-size:13px}
</style></head><body>
<h1>GLIM56 실제 생성 대조실</h1>
<div class="meta" id="meta">불러오는 중</div>
<fieldset><legend>몸체</legend>
<label><input type="radio" name="variant" value="baseline" checked>GLIM50 기준선</label>
<label><input type="radio" name="variant" value="candidate">GLIM56A 3박 연결혼합</label>
</fieldset>
<label for="prompt">시작 문장</label>
<textarea id="prompt" rows="4">오늘 연구실에서 우리는</textarea>
<div class="row">
<label>생성법 <select id="mode"><option value="sample">표본</option><option value="greedy">최대값</option></select></label>
<label>길이 <input id="length" type="number" value="128" min="1" max="512"></label>
<label>온도 <input id="temperature" type="number" value="0.8" step="0.05"></label>
<label>top-k <input id="topk" type="number" value="40"></label>
<label>씨앗 <input id="seed" type="number" value="19000"></label>
<button id="generate">이어 쓰기</button>
</div>
<pre id="result">문장을 기다리는 중이야.</pre>
<script>
const $=id=>document.getElementById(id);
fetch('/api/metadata').then(r=>r.json()).then(d=>{
 $('meta').textContent=`${d.model} · ${d.device} · sidecar ${d.sidecar}`;
});
$('generate').onclick=async()=>{
 const body={
  variant:document.querySelector('input[name=variant]:checked').value,
  prompt:$('prompt').value,mode:$('mode').value,
  max_new:Number($('length').value),temperature:Number($('temperature').value),
  top_k:Number($('topk').value),seed:Number($('seed').value)
 };
 $('result').textContent='생성 중...';
 const r=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const d=await r.json();
 if(!r.ok)throw new Error(d.error||'생성 실패');
 $('result').textContent=d.prompt+d.continuation+`\\n\\n[${d.variant} · seed ${d.seed} · ${d.elapsed_seconds.toFixed(2)}초]`;
};
</script></body></html>"""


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
            raise AssertionError("GLIM56A sidecar identity mismatch")
        if payload.get("checkpoint_sha256") != e.EXPECTED_CHECKPOINT_SHA256:
            raise AssertionError("GLIM56A source checkpoint mismatch")
        self.baseline = e.FrameLinkMixer().to(self.device).eval()
        self.candidate = e.load_mixer(
            payload["mixer_state_dict"], self.device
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
        seed = int(request.get("seed", 19000))
        mixer = self.baseline if variant == "baseline" else self.candidate
        started = time.perf_counter()
        with self.lock:
            continuation = e.generate_with_link(
                self.model,
                mixer,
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
        "--sidecar", default="glim_56a_frame_three_beat_link_sidecar.pt"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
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
