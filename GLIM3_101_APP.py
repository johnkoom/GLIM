#!/usr/bin/env python3
"""Local browser UI for the completed GLIM3_101 100M checkpoint."""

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

from GLIM3_101_GENERATE_LOCAL import generate, load_checkpoint, verify_full_step


HTML = r"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>GLIM3 101 · 100M</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f3f5f4;
      --panel: #ffffff;
      --text: #18201d;
      --muted: #65716c;
      --line: #d8dfdc;
      --accent: #087a55;
      --accent-dark: #056341;
      --blue: #2369a8;
      --warm: #a45f0b;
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
    .shell { width: min(1040px, calc(100% - 28px)); margin: 22px auto 44px; }
    header {
      display: flex;
      justify-content: space-between;
      gap: 18px;
      padding-bottom: 15px;
      border-bottom: 1px solid var(--line);
    }
    h1 { margin: 0; font-size: 23px; line-height: 1.2; }
    .subtitle { margin-top: 5px; color: var(--muted); font-size: 13px; }
    .status { display: flex; align-items: center; gap: 7px; color: var(--accent-dark); font-weight: 750; white-space: nowrap; }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent); }
    .identity {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      margin: 16px 0 18px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 6px;
    }
    .fact { min-width: 0; padding: 11px 13px; border-right: 1px solid var(--line); }
    .fact:last-child { border-right: 0; }
    .fact-label { color: var(--muted); font-size: 11px; text-transform: uppercase; }
    .fact-value { margin-top: 4px; font-weight: 750; overflow-wrap: anywhere; }
    .workspace { display: grid; grid-template-columns: minmax(0, 1fr) 278px; gap: 16px; align-items: start; }
    .tool, .settings { background: var(--panel); border: 1px solid var(--line); border-radius: 6px; }
    .tool { padding: 16px; }
    .settings { padding: 14px; }
    label { display: block; margin-bottom: 7px; font-weight: 750; }
    textarea {
      display: block;
      width: 100%;
      min-height: 112px;
      resize: vertical;
      border: 1px solid #aeb9b4;
      border-radius: 5px;
      padding: 11px;
      color: var(--text);
      background: #fff;
      font: inherit;
      font-size: 16px;
      line-height: 1.55;
      letter-spacing: 0;
      outline: none;
    }
    textarea:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(8,122,85,.12); }
    .actions { display: flex; align-items: center; gap: 9px; margin-top: 11px; }
    button {
      border: 1px solid transparent;
      border-radius: 5px;
      padding: 9px 14px;
      font: inherit;
      font-weight: 750;
      cursor: pointer;
      letter-spacing: 0;
    }
    .primary { min-width: 88px; background: var(--accent); color: #fff; }
    .primary:hover { background: var(--accent-dark); }
    .primary:disabled { opacity: .55; cursor: wait; }
    .clear { background: #fff; color: var(--muted); border-color: var(--line); }
    .elapsed { margin-left: auto; color: var(--muted); font-variant-numeric: tabular-nums; }
    .result-wrap { margin-top: 17px; padding-top: 15px; border-top: 1px solid var(--line); }
    .result-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 8px; }
    .result-head h2 { margin: 0; font-size: 15px; }
    .run-meta { color: var(--warm); font-size: 12px; font-weight: 750; text-align: right; }
    #result {
      min-height: 220px;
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
    .setting { padding-bottom: 14px; margin-bottom: 14px; border-bottom: 1px solid var(--line); }
    .setting:last-child { padding-bottom: 0; margin-bottom: 0; border-bottom: 0; }
    .setting-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 7px; }
    .setting-row label { margin: 0; }
    output { color: var(--accent-dark); font-variant-numeric: tabular-nums; font-weight: 750; }
    input[type="range"] { width: 100%; accent-color: var(--accent); }
    input[type="number"] { width: 100%; border: 1px solid #aeb9b4; border-radius: 5px; padding: 8px; font: inherit; }
    .segments { display: grid; grid-template-columns: 1fr 1fr; gap: 4px; padding: 3px; background: #edf1ef; border-radius: 5px; }
    .segments input { position: absolute; opacity: 0; pointer-events: none; }
    .segments label { margin: 0; padding: 7px; border-radius: 4px; text-align: center; cursor: pointer; color: var(--muted); }
    .segments input:checked + label { background: #fff; color: var(--text); box-shadow: 0 1px 3px rgba(0,0,0,.12); }
    .presets { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; }
    .presets button { padding: 7px 4px; background: #fff; border-color: var(--line); color: var(--blue); font-size: 12px; }
    .disabled { opacity: .45; pointer-events: none; }
    .error { color: var(--error); border-left-color: var(--error) !important; }
    @media (max-width: 780px) {
      .shell { width: min(100% - 18px, 680px); margin-top: 13px; }
      .identity { grid-template-columns: 1fr 1fr; }
      .fact { border-bottom: 1px solid var(--line); }
      .fact:nth-child(even) { border-right: 0; }
      .fact:last-child { border-bottom: 0; }
      .workspace { grid-template-columns: 1fr; }
      .settings { grid-row: 1; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <header>
      <div>
        <h1>GLIM3 101 · 100M</h1>
        <div class="subtitle">역할 보존 이진 의미 조립 · GLIM frame-native 생성</div>
      </div>
      <div class="status"><span class="dot"></span><span id="status">모델 확인 중</span></div>
    </header>

    <section class="identity" aria-label="모델 정보">
      <div class="fact"><div class="fact-label">Training</div><div class="fact-value" id="training">-</div></div>
      <div class="fact"><div class="fact-label">Validation BPC</div><div class="fact-value" id="bpc">-</div></div>
      <div class="fact"><div class="fact-label">Context gain</div><div class="fact-value" id="context">-</div></div>
      <div class="fact"><div class="fact-label">Semantic margin</div><div class="fact-value" id="semantic">-</div></div>
      <div class="fact"><div class="fact-label">Device</div><div class="fact-value" id="device">-</div></div>
    </section>

    <section class="workspace">
      <div class="tool">
        <label for="prompt">프롬프트</label>
        <textarea id="prompt" spellcheck="false">사랑이란</textarea>
        <div class="actions">
          <button class="primary" id="generate">생성</button>
          <button class="clear" id="clear">지우기</button>
          <span class="elapsed" id="elapsed"></span>
        </div>
        <div class="result-wrap">
          <div class="result-head">
            <h2>GLIM3 출력</h2>
            <span class="run-meta" id="run-meta">대기 중</span>
          </div>
          <pre id="result">프롬프트를 입력하고 생성해 봐.</pre>
        </div>
      </div>

      <aside class="settings" aria-label="생성 설정">
        <div class="setting">
          <div class="setting-row"><label>모드</label></div>
          <div class="segments">
            <input type="radio" name="mode" id="sample" value="sample" checked><label for="sample">샘플링</label>
            <input type="radio" name="mode" id="greedy" value="greedy"><label for="greedy">그리디</label>
          </div>
        </div>
        <div class="setting">
          <div class="setting-row"><label>프리셋</label></div>
          <div class="presets">
            <button data-temp="0.70" data-topk="20">좁게</button>
            <button data-temp="0.85" data-topk="40">기준</button>
            <button data-temp="1.00" data-topk="80">넓게</button>
          </div>
        </div>
        <div class="setting">
          <div class="setting-row"><label for="length">생성 길이</label><output id="length-out">160</output></div>
          <input id="length" type="range" min="32" max="512" step="16" value="160">
        </div>
        <div class="setting sampling-setting">
          <div class="setting-row"><label for="temperature">Temperature</label><output id="temperature-out">0.85</output></div>
          <input id="temperature" type="range" min="0.10" max="1.50" step="0.05" value="0.85">
        </div>
        <div class="setting sampling-setting">
          <div class="setting-row"><label for="topk">Top-k</label><output id="topk-out">40</output></div>
          <input id="topk" type="range" min="1" max="200" step="1" value="40">
        </div>
        <div class="setting">
          <div class="setting-row"><label for="seed">Seed</label></div>
          <input id="seed" type="number" min="0" max="2147483647" value="3101">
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

    const syncMode = () => {
      const greedy = $('greedy').checked;
      document.querySelectorAll('.sampling-setting').forEach(node => node.classList.toggle('disabled', greedy));
      $('run-meta').textContent = greedy ? 'GREEDY' : 'SAMPLE';
    };
    document.querySelectorAll('input[name="mode"]').forEach(input => input.addEventListener('change', syncMode));
    document.querySelectorAll('.presets button').forEach(button => button.addEventListener('click', () => {
      $('sample').checked = true;
      $('temperature').value = button.dataset.temp;
      $('topk').value = button.dataset.topk;
      $('temperature').dispatchEvent(new Event('input'));
      $('topk').dispatchEvent(new Event('input'));
      syncMode();
    }));
    syncMode();

    async function loadMetadata() {
      const response = await fetch('/api/metadata');
      const data = await response.json();
      $('training').textContent = `${data.completed_steps.toLocaleString()} steps · ${data.seen_m.toFixed(0)}M`;
      $('bpc').textContent = data.validation_bpc.toFixed(4);
      $('context').textContent = `+${data.context_gain_bpc.toFixed(4)}`;
      $('semantic').textContent = `${data.semantic_margin_bpc >= 0 ? '+' : ''}${data.semantic_margin_bpc.toFixed(4)}`;
      $('device').textContent = data.device;
      $('status').textContent = data.strict_load && data.argmax_mismatch === 0 ? 'STRICT LOAD PASS' : '검증 실패';
    }

    async function runGeneration() {
      const prompt = $('prompt').value;
      if (!prompt.length) { $('prompt').focus(); return; }
      const mode = document.querySelector('input[name="mode"]:checked').value;
      const button = $('generate'), result = $('result');
      button.disabled = true;
      button.textContent = '생성 중';
      result.classList.remove('error');
      result.textContent = 'GLIM3가 생성 중이야...';
      $('elapsed').textContent = '';
      try {
        const response = await fetch('/api/generate', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            prompt,
            mode,
            max_new: Number($('length').value),
            temperature: Number($('temperature').value),
            top_k: Number($('topk').value),
            seed: Number($('seed').value)
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || '생성 실패');
        result.textContent = data.prompt + data.continuation;
        $('elapsed').textContent = `${data.elapsed_seconds.toFixed(2)}s · ${data.characters_per_second.toFixed(1)}자/s`;
        $('run-meta').textContent = `${mode.toUpperCase()} · repeat4 ${data.repeat4.toFixed(3)} · seed ${data.seed}`;
      } catch (error) {
        result.classList.add('error');
        result.textContent = error.message;
      } finally {
        button.disabled = false;
        button.textContent = '생성';
      }
    }

    $('generate').addEventListener('click', runGeneration);
    $('prompt').addEventListener('keydown', event => {
      if (event.ctrlKey && event.key === 'Enter') runGeneration();
    });
    $('clear').addEventListener('click', () => {
      $('prompt').value = '';
      $('result').textContent = '프롬프트를 입력하고 생성해 봐.';
      $('elapsed').textContent = '';
      $('prompt').focus();
    });
    loadMetadata().catch(error => { $('status').textContent = '연결 실패'; });
  </script>
</body>
</html>
"""


class GLIM3Runtime:
    def __init__(self, checkpoint: Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.metadata, self.char_to_id, self.id_to_char = load_checkpoint(
            checkpoint, self.device
        )
        self.verification = verify_full_step(
            self.model, len(self.char_to_id), self.device
        )
        self.model.eval()
        self.lock = threading.Lock()

    def metadata_response(self) -> dict:
        return {
            **self.metadata,
            "strict_load": True,
            "argmax_mismatch": self.verification["argmax_mismatch"],
            "device": (
                torch.cuda.get_device_name(0)
                if self.device.type == "cuda"
                else "CPU"
            ),
            "amp_dtype": str(getattr(__import__("GLIM3_101_100M_200M_EP1_COLAB"), "AMP_DTYPE", "none")),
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
        temperature = min(2.0, max(0.05, float(request.get("temperature", 0.85))))
        top_k = min(len(self.char_to_id) - 1, max(1, int(request.get("top_k", 40))))
        seed = min(2_147_483_647, max(0, int(request.get("seed", 3101))))

        with self.lock:
            result = generate(
                self.model,
                prompt,
                self.char_to_id,
                self.id_to_char,
                self.device,
                max_new,
                0.0 if mode == "greedy" else temperature,
                1 if mode == "greedy" else top_k,
                seed,
            )
        return {"prompt": prompt, "mode": mode, **result}


def make_handler(runtime: GLIM3Runtime):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GLIM3-101/1.0"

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
                self.send_json({"ok": True, "model": "GLIM3_101_100M_EP1"})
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
                self.send_json(
                    {"error": f"생성 오류: {type(error).__name__}: {error}"},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args, _ = parser.parse_known_args()

    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    print(f"[LOAD] {checkpoint}")
    runtime = GLIM3Runtime(checkpoint)
    print(
        f"[MODEL] GLIM3_101_100M_EP1 strict-load=PASS "
        f"BPC={runtime.metadata['validation_bpc']:.4f} "
        f"argmax-mismatch={runtime.verification['argmax_mismatch']:.3e} "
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
