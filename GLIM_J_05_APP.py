#!/usr/bin/env python3
"""Local prompt UI for the completed GLIM-J05 v41 1GB checkpoint."""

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

from GLIM_J_05_GENERATE_LOCAL import generate, load_checkpoint, verify_full_step


HTML = r"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>GLIM 글몸 생성기</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f4f6f5;
      --panel: #ffffff;
      --text: #18201d;
      --muted: #65716c;
      --line: #d9dfdc;
      --accent: #087a55;
      --accent-dark: #056341;
      --warm: #b86c12;
      --error: #b42318;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, "Pretendard", "Noto Sans KR", system-ui, sans-serif;
      font-size: 14px;
      letter-spacing: 0;
    }
    .shell { width: min(980px, calc(100% - 28px)); margin: 24px auto 48px; }
    header {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 20px;
      padding: 0 0 16px;
      border-bottom: 1px solid var(--line);
    }
    h1 { margin: 0; font-size: 24px; line-height: 1.2; font-weight: 760; }
    .subtitle { margin-top: 5px; color: var(--muted); font-size: 13px; }
    .status { display: flex; align-items: center; gap: 7px; color: var(--accent-dark); font-weight: 700; white-space: nowrap; }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent); }
    .identity {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 0;
      margin: 16px 0 20px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 6px;
    }
    .fact { padding: 12px 14px; border-right: 1px solid var(--line); min-width: 0; }
    .fact:last-child { border-right: 0; }
    .fact-label { color: var(--muted); font-size: 11px; text-transform: uppercase; }
    .fact-value { margin-top: 4px; font-weight: 700; overflow-wrap: anywhere; }
    .workspace {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 260px;
      gap: 18px;
      align-items: start;
    }
    .tool, .settings {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 6px;
    }
    .tool { padding: 16px; }
    .settings { padding: 14px; }
    label { display: block; margin-bottom: 7px; font-weight: 700; }
    textarea {
      display: block;
      width: 100%;
      min-height: 122px;
      resize: vertical;
      border: 1px solid #aeb9b4;
      border-radius: 5px;
      padding: 12px;
      color: var(--text);
      background: #fff;
      font: inherit;
      font-size: 16px;
      line-height: 1.55;
      letter-spacing: 0;
      outline: none;
    }
    textarea:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(8,122,85,.12); }
    .actions { display: flex; align-items: center; gap: 10px; margin-top: 12px; }
    button {
      border: 1px solid transparent;
      border-radius: 5px;
      padding: 9px 14px;
      font: inherit;
      font-weight: 750;
      cursor: pointer;
      letter-spacing: 0;
    }
    .primary { background: var(--accent); color: white; min-width: 92px; }
    .primary:hover { background: var(--accent-dark); }
    .primary:disabled { opacity: .55; cursor: wait; }
    .clear { background: #fff; color: var(--muted); border-color: var(--line); }
    .elapsed { color: var(--muted); margin-left: auto; font-variant-numeric: tabular-nums; }
    .result-wrap { margin-top: 18px; border-top: 1px solid var(--line); padding-top: 16px; }
    .result-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
    .result-head h2 { margin: 0; font-size: 15px; }
    .mode-tag { color: var(--warm); font-size: 12px; font-weight: 750; }
    #result {
      min-height: 200px;
      margin: 0;
      padding: 14px;
      border-left: 3px solid var(--accent);
      background: #f8faf9;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      font-family: "Noto Sans KR", system-ui, sans-serif;
      font-size: 16px;
      line-height: 1.72;
      letter-spacing: 0;
    }
    .setting { padding: 0 0 15px; margin: 0 0 15px; border-bottom: 1px solid var(--line); }
    .setting:last-child { border-bottom: 0; margin-bottom: 0; padding-bottom: 0; }
    .setting-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
    .setting-row label { margin: 0; }
    output { color: var(--accent-dark); font-variant-numeric: tabular-nums; font-weight: 750; }
    input[type="range"] { width: 100%; accent-color: var(--accent); }
    .segments { display: grid; grid-template-columns: 1fr 1fr; gap: 4px; padding: 3px; background: #edf1ef; border-radius: 5px; }
    .segments input { position: absolute; opacity: 0; pointer-events: none; }
    .segments label { margin: 0; padding: 7px; border-radius: 4px; text-align: center; cursor: pointer; color: var(--muted); }
    .segments input:checked + label { background: white; color: var(--text); box-shadow: 0 1px 3px rgba(0,0,0,.12); }
    .error { color: var(--error); border-left-color: var(--error) !important; }
    @media (max-width: 760px) {
      .shell { width: min(100% - 18px, 680px); margin-top: 14px; }
      header { align-items: flex-start; }
      .identity { grid-template-columns: 1fr 1fr; }
      .fact:nth-child(2) { border-right: 0; }
      .fact:nth-child(-n+2) { border-bottom: 1px solid var(--line); }
      .workspace { grid-template-columns: 1fr; }
      .settings { grid-row: 1; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <header>
      <div>
        <h1 id="apptitle">GLIM 글몸 생성기</h1>
        <div class="subtitle" id="appsubtitle">완주 체크포인트 로딩 중…</div>
      </div>
      <div class="status"><span class="dot"></span><span id="status">모델 확인 중</span></div>
    </header>

    <section class="identity" aria-label="모델 정보">
      <div class="fact"><div class="fact-label">Checkpoint</div><div class="fact-value" id="checkpoint">-</div></div>
      <div class="fact"><div class="fact-label">Training</div><div class="fact-value" id="training">-</div></div>
      <div class="fact"><div class="fact-label">Validation BPC</div><div class="fact-value" id="bpc">-</div></div>
      <div class="fact"><div class="fact-label">External model</div><div class="fact-value">NONE</div></div>
    </section>

    <section class="workspace">
      <div class="tool">
        <label for="prompt">프롬프트</label>
        <textarea id="prompt" spellcheck="false">봄비가 내리는 저녁</textarea>
        <div class="actions">
          <button class="primary" id="generate">생성</button>
          <button class="clear" id="clear">지우기</button>
          <span class="elapsed" id="elapsed"></span>
        </div>
        <div class="result-wrap">
          <div class="result-head"><h2>GLIM 출력</h2><span class="mode-tag" id="mode-tag">SAMPLE</span></div>
          <pre id="result">대기 중</pre>
        </div>
      </div>

      <aside class="settings" aria-label="생성 설정">
        <div class="setting">
          <div class="setting-row"><label>모드</label></div>
          <div class="segments">
            <input type="radio" name="mode" id="sample" value="sample" checked><label for="sample">샘플</label>
            <input type="radio" name="mode" id="greedy" value="greedy"><label for="greedy">그리디</label>
          </div>
        </div>
        <div class="setting">
          <div class="setting-row"><label for="length">생성 길이</label><output id="length-out">160</output></div>
          <input id="length" type="range" min="32" max="512" step="16" value="160">
        </div>
        <div class="setting">
          <div class="setting-row"><label for="temperature">Temperature</label><output id="temperature-out">0.80</output></div>
          <input id="temperature" type="range" min="0.10" max="1.50" step="0.05" value="0.80">
        </div>
        <div class="setting">
          <div class="setting-row"><label for="topk">Top-k</label><output id="topk-out">40</output></div>
          <input id="topk" type="range" min="1" max="200" step="1" value="40">
        </div>
      </aside>
    </section>
  </main>
  <script>
    const $ = id => document.getElementById(id);
    const bindRange = (id, digits = 0) => {
      const input = $(id), output = $(id + '-out');
      const sync = () => output.textContent = Number(input.value).toFixed(digits);
      input.addEventListener('input', sync); sync();
    };
    bindRange('length'); bindRange('temperature', 2); bindRange('topk');

    async function loadMetadata() {
      const response = await fetch('/api/metadata');
      const data = await response.json();
      $('checkpoint').textContent = data.experiment_name;
      $('apptitle').textContent = data.display_name;
      $('appsubtitle').textContent = data.experiment_name + ' checkpoint';
      $('training').textContent = `${data.completed_steps.toLocaleString()} steps / ${data.corpus_label}`;
      $('bpc').textContent = `${data.initial_bpc.toFixed(4)} → ${data.final_bpc.toFixed(4)}`;
      $('status').textContent = data.strict_load ? 'STRICT LOAD PASS' : 'LOAD FAIL';
    }

    $('generate').addEventListener('click', async () => {
      const prompt = $('prompt').value;
      if (!prompt.length) { $('prompt').focus(); return; }
      const mode = document.querySelector('input[name="mode"]:checked').value;
      const button = $('generate'), result = $('result');
      button.disabled = true; button.textContent = '생성 중';
      result.classList.remove('error'); result.textContent = '생성 중...';
      $('mode-tag').textContent = mode.toUpperCase();
      const started = performance.now();
      try {
        const response = await fetch('/api/generate', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            prompt,
            mode,
            max_new: Number($('length').value),
            temperature: Number($('temperature').value),
            top_k: Number($('topk').value)
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || '생성 실패');
        result.textContent = data.prompt + data.continuation;
        $('elapsed').textContent = `${data.elapsed_seconds.toFixed(2)}s`;
      } catch (error) {
        result.classList.add('error'); result.textContent = error.message;
      } finally {
        button.disabled = false; button.textContent = '생성';
      }
    });
    $('clear').addEventListener('click', () => {
      $('prompt').value = ''; $('result').textContent = '대기 중'; $('elapsed').textContent = ''; $('prompt').focus();
    });
    loadMetadata().catch(error => { $('status').textContent = '연결 실패'; });
  </script>
</body>
</html>
"""


class GLIMRuntime:
    def __init__(self, checkpoint: Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_name = Path(checkpoint).name
        self.model, self.metadata, self.char_to_id, self.id_to_char = load_checkpoint(
            checkpoint, self.device
        )
        self.verification = verify_full_step(
            self.model, len(self.id_to_char), self.device
        )
        self.model.eval()
        self.lock = threading.Lock()
        self.request_count = 0

    def metadata_response(self) -> dict:
        experiment_name = self.metadata.get("experiment_name", "unknown")
        # ⚠ 2G 체크포인트(J26/48)는 experiment_name을 J05에서 물려받아 자기 이름을
        # J05라고 우긴다. 그래서 문패는 내부 꼬리표가 아니라 파일 이름으로 정한다.
        name = self.checkpoint_name.lower()
        if any(tag in name for tag in ("clean2g", "j_26", "_48", "glim48")):
            display_name, corpus_label = "GLIM 2G", "정제 2G"
        elif any(tag in name for tag in ("1g", "j_05", "longctx")):
            display_name, corpus_label = "GLIM 1G (J05)", "1G"
        else:
            display_name, corpus_label = self.checkpoint_name, "?"
        initial_validation = self.metadata.get("initial_validation") or {}
        final_validation = self.metadata.get("final_validation") or {}
        return {
            "experiment_name": self.checkpoint_name,
            "internal_name": experiment_name,
            "display_name": display_name,
            "corpus_label": corpus_label,
            "source_experiment": self.metadata["source_experiment"],
            "completed_steps": self.metadata["completed_steps"],
            "total_steps": self.metadata["total_steps"],
            "initial_bpc": float(initial_validation.get("bpc", float("nan"))),
            "final_bpc": float(final_validation.get("bpc", float("nan"))),
            "strict_load": True,
            "argmax_mismatch": self.verification["argmax_mismatch"],
            "external_pretrained_model": None,
            "device": str(self.device),
        }

    def run(self, request: dict) -> dict:
        prompt = request.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("프롬프트가 비어 있어")
        if len(prompt) > 4096:
            raise ValueError("프롬프트는 4096자 이하여야 해")
        mode = request.get("mode", "sample")
        if mode not in {"sample", "greedy"}:
            raise ValueError("지원하지 않는 생성 모드야")
        max_new = min(512, max(1, int(request.get("max_new", 160))))
        temperature = min(2.0, max(0.05, float(request.get("temperature", 0.8))))
        top_k = min(len(self.id_to_char), max(1, int(request.get("top_k", 40))))

        with self.lock:
            self.request_count += 1
            seed = 4105 + self.request_count
            started = time.perf_counter()
            continuation = generate(
                self.model,
                prompt,
                self.char_to_id,
                self.id_to_char,
                self.device,
                max_new,
                0.0 if mode == "greedy" else temperature,
                0 if mode == "greedy" else top_k,
                seed,
            )
            elapsed = time.perf_counter() - started
        return {
            "prompt": prompt,
            "continuation": continuation,
            "mode": mode,
            "elapsed_seconds": elapsed,
            "seed": seed,
            "model_identity": self.checkpoint_name,
        }


def make_handler(runtime: GLIMRuntime):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GLIMJ05/1.0"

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
            elif path == "/api/metadata":
                self.send_json(runtime.metadata_response())
            elif path == "/health":
                self.send_json({"ok": True, "model": runtime.metadata.get("experiment_name", "unknown")})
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
                self.send_json(runtime.run(request))
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except Exception as error:
                print(f"[ERROR] {type(error).__name__}: {error}")
                self.send_json({"error": f"생성 오류: {type(error).__name__}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="glim_j_05_longctx_1g_ep1.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args, _ = parser.parse_known_args()

    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    print(f"[LOAD] {checkpoint}")
    runtime = GLIMRuntime(checkpoint)
    print(
        f"[MODEL] {runtime.metadata.get('experiment_name', 'unknown')} | strict-load=PASS | "
        f"argmax-mismatch={runtime.verification['argmax_mismatch']:.3e} | "
        "external-model=NONE"
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"[URL] http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
