#!/usr/bin/env python3
"""GLIM58A와 원본 GLIM50을 동일 조건으로 생성 비교하는 로컬 웹앱."""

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

import GLIM_58A_EVENT_CHANGE_RWKV_WRITE_GATE_LOCAL as experiment
from GLIM_50_GENERATE_LOCAL import load_checkpoint, verify_full_step


HTML = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GLIM58 실제 생성 비교</title>
<style>
body{font-family:system-ui,sans-serif;max-width:980px;margin:36px auto;padding:0 18px;background:#10151d;color:#e8eef7}
h1{margin-bottom:8px}.sub{color:#9fb0c5;margin-bottom:24px}
textarea{width:100%;box-sizing:border-box;min-height:80px;padding:12px;background:#17202b;color:#fff;border:1px solid #35465a;border-radius:8px}
.row{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}
label{display:flex;gap:7px;align-items:center}
input,select,button{padding:8px;border-radius:7px;border:1px solid #35465a;background:#17202b;color:#fff}
button{background:#3b78e7;border:0;font-weight:700;cursor:pointer}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.card{background:#17202b;border:1px solid #35465a;border-radius:10px;padding:14px}
pre{white-space:pre-wrap;word-break:break-word;min-height:180px}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<h1>GLIM58 사건변화 쓰기문</h1>
<div class="sub" id="meta">모델을 확인하는 중…</div>
<textarea id="prompt">오늘 연구실에서 우리는</textarea>
<div class="row">
<label>방식 <select id="mode"><option value="greedy">탐욕</option><option value="sample">표본추출</option></select></label>
<label>온도 <input id="temperature" type="number" value="0.8" min="0.05" max="2" step="0.05"></label>
<label>상위 <input id="top_k" type="number" value="40" min="1" max="2561"></label>
<label>길이 <input id="max_new" type="number" value="128" min="1" max="512"></label>
<label>씨앗 <input id="seed" type="number" value="21000"></label>
<button id="run">같은 조건으로 둘 다 생성</button>
</div>
<div class="grid">
<section class="card"><h2>원본 GLIM50</h2><pre id="baseline"></pre></section>
<section class="card"><h2>GLIM58 후보</h2><pre id="candidate"></pre></section>
</div>
<script>
fetch('/api/metadata').then(r=>r.json()).then(d=>{
 document.getElementById('meta').textContent=`${d.model} · ${d.device} · 시작점 argmax 불일치 ${d.argmax_mismatch}`;
});
async function one(variant){
 const body={
  prompt:document.getElementById('prompt').value,
  variant,
  mode:document.getElementById('mode').value,
  temperature:Number(document.getElementById('temperature').value),
  top_k:Number(document.getElementById('top_k').value),
  max_new:Number(document.getElementById('max_new').value),
  seed:Number(document.getElementById('seed').value)
 };
 const r=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const d=await r.json();
 if(!r.ok) throw new Error(d.error||'생성 실패');
 return d;
}
document.getElementById('run').onclick=async()=>{
 const button=document.getElementById('run');button.disabled=true;
 document.getElementById('baseline').textContent='생성 중…';
 document.getElementById('candidate').textContent='생성 중…';
 try{
  const b=await one('baseline');document.getElementById('baseline').textContent=b.continuation;
  const c=await one('candidate');document.getElementById('candidate').textContent=c.continuation;
 }catch(e){document.getElementById('candidate').textContent=String(e)}
 finally{button.disabled=false}
};
</script>
</body>
</html>"""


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
            raise AssertionError("GLIM58A sidecar identity mismatch")
        if (
            payload.get("checkpoint_sha256")
            != experiment.EXPECTED_CHECKPOINT_SHA256
        ):
            raise AssertionError("GLIM58A source checkpoint mismatch")
        raw_stats = payload["change_stats"]
        self.stats = experiment.ChangeStats(
            mean=float(raw_stats["mean"]),
            std=float(raw_stats["std"]),
        )
        self.baseline = experiment.EventWriteGate().to(
            self.device
        ).eval()
        self.candidate = experiment.load_gate(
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
        gate = self.baseline if variant == "baseline" else self.candidate
        started = time.perf_counter()
        with self.lock:
            continuation = experiment.generate_with_gate(
                self.model,
                gate,
                self.stats,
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
            print(
                f"[HTTP] {self.address_string()} "
                f"{format_string % args}"
            )

        def send_bytes(
            self,
            body: bytes,
            content_type: str,
            status=HTTPStatus.OK,
        ):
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
                self.send_bytes(
                    HTML.encode("utf-8"), "text/html; charset=utf-8"
                )
            elif path == "/health":
                self.send_json(
                    {"ok": True, "model": experiment.EXPERIMENT_NAME}
                )
            elif path == "/api/metadata":
                self.send_json(
                    {
                        "model": experiment.EXPERIMENT_NAME,
                        "device": str(runtime.device),
                        "sidecar": runtime.sidecar_name,
                        "argmax_mismatch": runtime.verification[
                            "argmax_mismatch"
                        ],
                    }
                )
            else:
                self.send_json(
                    {"error": "not found"}, HTTPStatus.NOT_FOUND
                )

        def do_POST(self):
            if urlparse(self.path).path != "/api/generate":
                self.send_json(
                    {"error": "not found"}, HTTPStatus.NOT_FOUND
                )
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                request = json.loads(
                    self.rfile.read(length).decode("utf-8")
                )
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
        "--checkpoint",
        default="glim_50_finite_role_replay_2g_ep1.pt",
    )
    parser.add_argument(
        "--sidecar",
        default="glim_58a_event_change_rwkv_write_gate_sidecar.pt",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8768)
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
        (args.host, args.port), make_handler(runtime)
    )
    print(f"[URL] http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
