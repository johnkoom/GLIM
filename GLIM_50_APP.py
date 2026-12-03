#!/usr/bin/env python3
"""GLIM50 최종 체크포인트 전용 로컬 문장 생성 웹앱."""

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

from GLIM_50_GENERATE_LOCAL import (
    EXPERIMENT_NAME,
    generate,
    load_checkpoint,
    verify_full_step,
)


HTML = r"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>GLIM50 문장 실험실</title>
  <style>
    :root {
      color-scheme: dark;
      --bg:#080d13; --panel:#111a24; --panel2:#162230; --line:#283a4d;
      --text:#edf5fa; --muted:#91a4b5; --gold:#f3c969; --cyan:#68d5d2;
      --green:#76df9d; --red:#ff7e79;
    }
    * { box-sizing:border-box }
    body {
      margin:0; background:
        radial-gradient(circle at 15% 0%,#193448 0,transparent 35%),
        radial-gradient(circle at 90% 10%,#3a2b1b 0,transparent 25%),var(--bg);
      color:var(--text); font-family:"Pretendard","Noto Sans KR",system-ui,sans-serif;
    }
    main { width:min(1050px,calc(100% - 28px)); margin:24px auto 48px }
    header { display:flex; justify-content:space-between; gap:18px; align-items:flex-start }
    h1 { margin:0; font-size:27px; letter-spacing:-.03em }
    .subtitle { color:var(--muted); margin-top:6px; font-size:13px }
    .status { color:var(--green); font-weight:800; white-space:nowrap }
    .status::before { content:""; display:inline-block; width:8px; height:8px;
      margin-right:7px; border-radius:50%; background:var(--green);
      box-shadow:0 0 14px var(--green) }
    .facts { display:grid; grid-template-columns:repeat(4,1fr); gap:1px;
      margin:18px 0; overflow:hidden; border:1px solid var(--line); border-radius:10px;
      background:var(--line) }
    .fact { background:rgba(17,26,36,.96); padding:13px 15px; min-width:0 }
    .label { color:var(--muted); font-size:11px; text-transform:uppercase }
    .value { margin-top:5px; font-weight:800; overflow-wrap:anywhere }
    .grid { display:grid; grid-template-columns:minmax(0,1fr) 270px; gap:16px }
    .box { background:rgba(17,26,36,.94); border:1px solid var(--line);
      border-radius:10px; padding:17px; box-shadow:0 18px 60px rgba(0,0,0,.18) }
    label { display:block; font-weight:800; margin-bottom:8px }
    textarea { width:100%; min-height:115px; resize:vertical; border:1px solid #41566a;
      border-radius:8px; padding:13px; background:#0b131c; color:var(--text);
      font:inherit; font-size:17px; line-height:1.55; outline:none }
    textarea:focus { border-color:var(--cyan); box-shadow:0 0 0 3px #68d5d222 }
    .actions { display:flex; gap:9px; margin-top:11px; align-items:center }
    button { border:0; border-radius:7px; padding:10px 15px; cursor:pointer;
      font:inherit; font-weight:850 }
    #generate { background:var(--gold); color:#211704 }
    #generate:disabled { opacity:.55; cursor:wait }
    #clear { background:var(--panel2); color:var(--muted); border:1px solid var(--line) }
    #elapsed { margin-left:auto; color:var(--muted); font-variant-numeric:tabular-nums }
    .result-head { display:flex; justify-content:space-between; margin:20px 0 8px }
    .result-head strong { color:var(--cyan) }
    #result { min-height:220px; margin:0; padding:15px; border-radius:8px;
      border-left:3px solid var(--cyan); background:#0a121a; white-space:pre-wrap;
      overflow-wrap:anywhere; font-family:inherit; font-size:17px; line-height:1.75 }
    .setting { padding-bottom:16px; margin-bottom:16px; border-bottom:1px solid var(--line) }
    .setting:last-child { border:0; margin:0; padding:0 }
    .setting-row { display:flex; justify-content:space-between; align-items:center }
    output { color:var(--gold); font-weight:800 }
    input[type=range] { width:100%; accent-color:var(--gold) }
    .modes { display:grid; grid-template-columns:1fr 1fr; gap:5px }
    .modes input { position:absolute; opacity:0 }
    .modes label { margin:0; padding:8px; text-align:center; border-radius:6px;
      background:#0b131c; color:var(--muted); cursor:pointer }
    .modes input:checked + label { background:#244055; color:var(--text) }
    .warning { margin-top:15px; color:var(--muted); font-size:12px; line-height:1.5 }
    .error { color:var(--red)!important; border-left-color:var(--red)!important }
    @media(max-width:760px) {
      .facts { grid-template-columns:1fr 1fr } .grid { grid-template-columns:1fr }
      aside { grid-row:1 }
    }
  </style>
</head>
<body>
<main>
  <header>
    <div><h1>GLIM50 문장 실험실</h1>
      <div class="subtitle">외부 언어모형 없이 GLIM50 체크포인트가 직접 이어 쓴다.</div></div>
    <div class="status" id="status">모형 확인 중</div>
  </header>
  <section class="facts">
    <div class="fact"><div class="label">체크포인트</div><div class="value" id="checkpoint">-</div></div>
    <div class="fact"><div class="label">학습</div><div class="value" id="training">-</div></div>
    <div class="fact"><div class="label">검증 BPC</div><div class="value" id="bpc">-</div></div>
    <div class="fact"><div class="label">역할 되살림</div><div class="value" id="role">-</div></div>
  </section>
  <section class="grid">
    <div class="box">
      <label for="prompt">시작 문장</label>
      <textarea id="prompt" spellcheck="false">오늘 연구실에서 우리는</textarea>
      <div class="actions">
        <button id="generate">이어 쓰기</button><button id="clear">지우기</button>
        <span id="elapsed"></span>
      </div>
      <div class="result-head"><strong>GLIM50 출력</strong><span id="mode-tag">표본 뽑기</span></div>
      <pre id="result">문장을 기다리는 중이야.</pre>
    </div>
    <aside class="box">
      <div class="setting">
        <div class="setting-row"><label>생성 방식</label></div>
        <div class="modes">
          <input type="radio" name="mode" id="sample" value="sample" checked><label for="sample">표본 뽑기</label>
          <input type="radio" name="mode" id="greedy" value="greedy"><label for="greedy">최댓값</label>
        </div>
      </div>
      <div class="setting"><div class="setting-row"><label for="length">새 글자 수</label><output id="length-out">128</output></div>
        <input id="length" type="range" min="16" max="512" step="16" value="128"></div>
      <div class="setting"><div class="setting-row"><label for="temperature">흔들기 온도</label><output id="temperature-out">0.80</output></div>
        <input id="temperature" type="range" min="0.10" max="1.50" step="0.05" value="0.80"></div>
      <div class="setting"><div class="setting-row"><label for="topk">후보 수</label><output id="topk-out">40</output></div>
        <input id="topk" type="range" min="1" max="200" step="1" value="40"></div>
      <div class="warning">출력은 진단 표본이야. 한 문장이 멋져도 의미 이해 판정은 별도 관문으로 봐야 해.</div>
    </aside>
  </section>
</main>
<script>
const $=id=>document.getElementById(id);
function bind(id,digits=0){const i=$(id),o=$(id+'-out');const f=()=>o.textContent=Number(i.value).toFixed(digits);i.addEventListener('input',f);f()}
bind('length');bind('temperature',2);bind('topk');
async function metadata(){
  const r=await fetch('/api/metadata'),d=await r.json();
  $('checkpoint').textContent=d.experiment_name;
  $('training').textContent=`${d.completed_steps.toLocaleString()} / ${d.total_steps.toLocaleString()} 단계`;
  $('bpc').textContent=`${d.initial_bpc.toFixed(4)} → ${d.final_bpc.toFixed(4)}`;
  $('role').textContent=`${(d.role_accuracy*100).toFixed(1)}% · 대조 +${(d.role_gap*100).toFixed(1)}%p`;
  $('status').textContent=d.strict_load&&d.argmax_mismatch===0?'엄격 적재 통과':'검증 실패';
}
$('generate').addEventListener('click',async()=>{
  const prompt=$('prompt').value;if(!prompt){$('prompt').focus();return}
  const mode=document.querySelector('input[name=mode]:checked').value,b=$('generate'),out=$('result');
  b.disabled=true;b.textContent='생성 중';out.classList.remove('error');out.textContent='GLIM50이 생각을 잇는 중…';
  $('mode-tag').textContent=mode==='greedy'?'최댓값':'표본 뽑기';
  try{
    const r=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
      prompt,mode,max_new:Number($('length').value),temperature:Number($('temperature').value),top_k:Number($('topk').value)})});
    const d=await r.json();if(!r.ok)throw new Error(d.error||'생성 실패');
    out.textContent=d.prompt+d.continuation;$('elapsed').textContent=`${d.elapsed_seconds.toFixed(2)}초`;
  }catch(e){out.classList.add('error');out.textContent=e.message}
  finally{b.disabled=false;b.textContent='이어 쓰기'}
});
$('clear').addEventListener('click',()=>{$('prompt').value='';$('result').textContent='문장을 기다리는 중이야.';$('elapsed').textContent='';$('prompt').focus()});
metadata().catch(e=>{$('status').textContent='연결 실패'});
</script>
</body></html>"""


class GLIMRuntime:
    def __init__(self, checkpoint: Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_name = checkpoint.name
        (
            self.model,
            self.metadata,
            self.char_to_id,
            self.id_to_char,
        ) = load_checkpoint(checkpoint, self.device)
        self.verification = verify_full_step(
            self.model, len(self.id_to_char), self.device
        )
        self.model.eval()
        self.lock = threading.Lock()
        self.request_count = 0

    def metadata_response(self) -> dict:
        initial = self.metadata["initial_validation"]
        final = self.metadata["final_validation"]
        role = self.metadata["finite_role_replay"]["aggregate"]
        return {
            "experiment_name": EXPERIMENT_NAME,
            "checkpoint_file": self.checkpoint_name,
            "checkpoint_sha256": self.metadata["checkpoint_sha256"],
            "source_experiment": self.metadata["source_experiment"],
            "completed_steps": int(self.metadata["completed_steps"]),
            "total_steps": int(self.metadata["total_steps"]),
            "initial_bpc": float(initial["bpc"]),
            "final_bpc": float(final["bpc"]),
            "role_accuracy": float(role["mean_exact_replay_accuracy"]),
            "role_gap": float(role["mean_control_gap"]),
            "strict_load": True,
            "argmax_mismatch": self.verification["argmax_mismatch"],
            "external_pretrained_model": None,
            "device": str(self.device),
        }

    def run(self, request: dict) -> dict:
        prompt = request.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("시작 문장이 비어 있어")
        if len(prompt) > 4096:
            raise ValueError("시작 문장은 4096자 이하여야 해")
        mode = request.get("mode", "sample")
        if mode not in {"sample", "greedy"}:
            raise ValueError("지원하지 않는 생성 방식이야")
        max_new = min(512, max(1, int(request.get("max_new", 128))))
        temperature = min(
            2.0, max(0.05, float(request.get("temperature", 0.8)))
        )
        top_k = min(
            len(self.id_to_char), max(1, int(request.get("top_k", 40)))
        )
        with self.lock:
            self.request_count += 1
            seed = 5050 + self.request_count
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
            "model_identity": EXPERIMENT_NAME,
        }


def make_handler(runtime: GLIMRuntime):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GLIM50/1.0"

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
                self.send_json(
                    {"ok": True, "model": EXPERIMENT_NAME, "device": str(runtime.device)}
                )
            else:
                self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            if urlparse(self.path).path != "/api/generate":
                self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 64 * 1024:
                    raise ValueError("요청 크기가 잘못됐어")
                request = json.loads(self.rfile.read(length).decode("utf-8"))
                self.send_json(runtime.run(request))
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except Exception as error:
                print(f"[ERROR] {type(error).__name__}: {error}")
                self.send_json(
                    {"error": f"생성 오류: {type(error).__name__}"},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    print(f"[LOAD] {checkpoint}")
    runtime = GLIMRuntime(checkpoint)
    print(
        f"[MODEL] {EXPERIMENT_NAME} strict-load=PASS "
        f"argmax-mismatch={runtime.verification['argmax_mismatch']:.3e} "
        f"device={runtime.device} external-model=NONE"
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
