#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local generation web app for a saved GLIM118 residual-lambda checkpoint."""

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

import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_118_RESIDUAL_LAMBDA_SLOPE_COLAB as g118


DEFAULT_DIRECTORY = Path(r"G:\내 드라이브\GLIM118")
DEFAULT_PORT = 8768


def checkpoint_candidates() -> list[Path]:
    return [
        DEFAULT_DIRECTORY / f"glim_118_r{size}m.pt"
        for size in (400, 200, 100, 50)
    ]


def choose_checkpoint(raw: str | None) -> Path:
    if raw:
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    for path in checkpoint_candidates():
        if path.is_file():
            return path.resolve()
    expected = "\n".join(str(path) for path in checkpoint_candidates())
    raise FileNotFoundError(
        "GLIM118 잔차 체크포인트가 아직 없어. 현재 학습 코드는 JSON만 남겼어. "
        f"패치된 118에서 R 트랙을 한 번 저장해야 해:\n{expected}"
    )


def repeated_ngram_ratio(text: str, n: int = 4) -> float:
    grams = [text[i : i + n] for i in range(max(0, len(text) - n + 1))]
    return 1.0 - len(set(grams)) / max(1, len(grams))


class Runtime:
    def __init__(self, checkpoint: Path) -> None:
        self.checkpoint = checkpoint
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("experiment_name") != g118.실험이름:
            raise RuntimeError("GLIM118 체크포인트가 아니야")
        if payload.get("arm") != "R" or payload.get("residual") is not True:
            raise RuntimeError("GLIM118 R 잔차 체크포인트가 아니야")
        self.payload = payload
        self.chars = list(payload["chars"])
        self.seq_len = int(payload["seq_len"])
        self.char_to_id = {character: index for index, character in enumerate(self.chars)}
        self.id_to_char = {
            index: character
            for index, character in enumerate(self.chars)
            if index != 0
        }
        g118._seq고정(self.seq_len)
        table = g62.구조표만들기(self.chars, "bits58")
        self.model = g62.GLIM62(table, "s", False, True, None)
        self.model.load_state_dict(payload["model_state"], strict=True)
        self.model.to(self.device).eval()
        self.lock = threading.Lock()

    def metadata(self) -> dict:
        return {
            "app": "GLIM118",
            "checkpoint": str(self.checkpoint),
            "tag": self.payload["tag"],
            "lambda_loss": self.payload["lambda_loss"],
            "metrics": self.payload["metrics"],
            "seq_len": self.seq_len,
            "vocab": len(self.chars),
            "device": torch.cuda.get_device_name(0)
            if self.device.type == "cuda"
            else "CPU",
        }

    @torch.inference_mode()
    def generate(self, request: dict) -> dict:
        prompt = request.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("프롬프트가 비어 있어")
        if len(prompt) > 2048:
            raise ValueError("프롬프트는 2048자 이하로 넣어줘")
        mode = request.get("mode", "sample")
        if mode not in {"sample", "greedy"}:
            raise ValueError("생성 모드는 sample 또는 greedy야")
        max_new = min(512, max(1, int(request.get("max_new", 160))))
        temperature = min(2.0, max(0.05, float(request.get("temperature", 0.8))))
        top_k = min(len(self.chars), max(1, int(request.get("top_k", 40))))
        seed = min(2_147_483_647, max(0, int(request.get("seed", 1180))))

        ids = [self.char_to_id.get(character, 0) for character in prompt]
        if not ids:
            ids = [self.char_to_id.get(" ", 0)]
        unknown = sum(token == 0 for token in ids)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        continuation: list[str] = []
        started = time.perf_counter()

        with self.lock:
            for _ in range(max_new):
                x = torch.tensor(
                    ids[-self.seq_len :], dtype=torch.long, device=self.device
                ).unsqueeze(0)
                with torch.autocast(
                    "cuda",
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda",
                ):
                    logits = self.model(x)[0, -1].float()
                if mode == "greedy":
                    token = int(logits.argmax())
                else:
                    scaled = logits / temperature
                    values, indices = torch.topk(scaled, top_k)
                    probabilities = torch.softmax(values, dim=-1)
                    selected = torch.multinomial(
                        probabilities, 1, generator=generator
                    )
                    token = int(indices[selected].item())
                ids.append(token)
                continuation.append(self.id_to_char.get(token, "�"))

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        text = "".join(continuation)
        return {
            "prompt": prompt,
            "continuation": text,
            "mode": mode,
            "repeat4": repeated_ngram_ratio(text),
            "elapsed_seconds": elapsed,
            "characters_per_second": len(text) / max(elapsed, 1e-9),
            "prompt_unknown_characters": unknown,
            "seed": seed,
        }


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GLIM118</title><style>
:root{color-scheme:dark;--bg:#0d1017;--card:#171c27;--line:#2a3243;--text:#edf2ff;--muted:#93a0b8;--accent:#9df0bc}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at top,#1b2638,var(--bg) 48%);color:var(--text);font:15px/1.55 system-ui,sans-serif}.shell{max-width:980px;margin:36px auto;padding:0 20px}h1{margin:0;font-size:28px}.sub{color:var(--muted);margin:4px 0 24px}.card{background:rgba(23,28,39,.96);border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:0 18px 60px #0005}textarea{width:100%;min-height:110px;resize:vertical;background:#0c1018;border:1px solid var(--line);border-radius:12px;color:var(--text);padding:14px;font:16px/1.6 inherit}.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin-top:14px}.field{display:grid;gap:5px;color:var(--muted);font-size:12px}.field input,.field select{width:110px;background:#0c1018;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:9px}button{border:0;border-radius:10px;background:var(--accent);color:#062014;font-weight:800;padding:11px 22px;cursor:pointer}button:disabled{opacity:.45}.status{margin-left:auto;color:var(--muted)}.result{margin-top:16px}.output{min-height:280px;white-space:pre-wrap;word-break:break-word;font-size:17px}.meta{color:var(--muted);font-size:12px;margin-bottom:12px}@media(max-width:760px){.status{width:100%;margin:0}}
</style></head><body><main class="shell">
<h1>GLIM118 · residual λ</h1><div class="sub" id="model">R 체크포인트 읽는 중</div>
<section class="card"><textarea id="prompt">인공지능이 긴 문맥을 기억하려면</textarea><div class="controls">
<label class="field">모드<select id="mode"><option value="sample">샘플</option><option value="greedy">그리디</option></select></label>
<label class="field">길이<input id="length" type="number" value="160" min="1" max="512"></label>
<label class="field">온도<input id="temp" type="number" value="0.8" min="0.05" max="2" step="0.05"></label>
<label class="field">Top-k<input id="topk" type="number" value="40" min="1" max="3000"></label>
<label class="field">시드<input id="seed" type="number" value="1180" min="0"></label>
<button id="go">생성</button><span class="status" id="status">준비 중</span></div></section>
<section class="card result"><div class="meta" id="meta"></div><div class="output" id="output">대기 중</div></section>
</main><script>
const $=id=>document.getElementById(id);let modelMeta=null;
async function boot(){const r=await fetch('/api/metadata');modelMeta=await r.json();$('model').textContent=`${modelMeta.tag} · BPC ${modelMeta.metrics.bpc.toFixed(4)} · λ ${modelMeta.lambda_loss.toFixed(4)} · ${modelMeta.device}`;$('status').textContent='준비 완료'}
$('go').onclick=async()=>{const b=$('go');b.disabled=true;$('status').textContent='생성 중…';try{const body={prompt:$('prompt').value,mode:$('mode').value,max_new:+$('length').value,temperature:+$('temp').value,top_k:+$('topk').value,seed:+$('seed').value};const r=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const d=await r.json();if(!r.ok)throw Error(d.error||'생성 실패');$('output').textContent=d.prompt+d.continuation;$('meta').textContent=`repeat4 ${d.repeat4.toFixed(3)} · ${d.elapsed_seconds.toFixed(1)}초 · ${d.characters_per_second.toFixed(1)}자/초 · OOV ${d.prompt_unknown_characters}`;$('status').textContent='완료';}catch(e){$('status').textContent=e.message}finally{b.disabled=false}};boot().catch(e=>{$('status').textContent=e.message});
</script></body></html>"""


def make_handler(runtime: Runtime):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GLIM118/1.0"

        def log_message(self, fmt, *args):
            print(f"[HTTP] {self.address_string()} {fmt % args}", flush=True)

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
            elif path == "/api/metadata":
                self.send_json(runtime.metadata())
            elif path == "/health":
                self.send_json({"ok": True, "model": "GLIM118"})
            else:
                self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            if urlparse(self.path).path != "/api/generate":
                self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 64 * 1024:
                    raise ValueError("잘못된 요청 크기야")
                request = json.loads(self.rfile.read(length).decode("utf-8"))
                self.send_json(runtime.generate(request))
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except Exception as error:
                print(f"[ERROR] {type(error).__name__}: {error}", flush=True)
                self.send_json(
                    {"error": f"생성 오류: {type(error).__name__}: {error}"},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args, _ = parser.parse_known_args()
    checkpoint = choose_checkpoint(args.checkpoint or None)
    print(f"[LOAD] {checkpoint}", flush=True)
    runtime = Runtime(checkpoint)
    metadata = runtime.metadata()
    print(
        f"[MODEL] {metadata['tag']} BPC={metadata['metrics']['bpc']:.4f} "
        f"lambda={metadata['lambda_loss']:.4f} device={metadata['device']}",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"[URL] http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
