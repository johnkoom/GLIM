#!/usr/bin/env python3
"""GLIM60 정식 역할선 체크포인트를 직접 여는 로컬 생성 웹앱.

이 앱은 외부 언어모형을 부르지 않는다. ``glim_60_role_lane_only.pt``의
GLIM50 언어 경로와 GLIM60G 세 층 유한 역할주소를 함께 읽는다.
역할 읽기는 관찰 뒤 즉시 지우며, 언어 생성 숨은상태에는 더하지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import torch

import GLIM_60_COLAB as glim60
import GLIM_60G_HIERARCHICAL_ROLE_ADDRESSES_LOCAL as role60g


실험이름 = "glim_60_role_lane_only_exact_rolling"

HTML = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GLIM60 문장 생성실</title>
<style>
:root{color-scheme:dark;--bg:#0c1118;--panel:#141d28;--line:#2b3c50;--ink:#eaf1f8;--muted:#9eafc1;--blue:#56a0ff;--green:#50d39a}
*{box-sizing:border-box} body{font-family:system-ui,-apple-system,"Noto Sans KR",sans-serif;max-width:980px;margin:34px auto;padding:0 18px;background:var(--bg);color:var(--ink)}
h1{font-size:28px;margin:0 0 6px}.sub{color:var(--muted);margin-bottom:20px;line-height:1.55}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;margin-top:14px}
textarea{width:100%;min-height:92px;padding:13px;resize:vertical;background:#0f1721;color:#fff;border:1px solid var(--line);border-radius:9px;font:inherit;line-height:1.55}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:13px 0 0}
label{display:flex;gap:7px;align-items:center;color:var(--muted)}
input,select,button{padding:9px 10px;border-radius:8px;border:1px solid var(--line);background:#0f1721;color:#fff}
input{width:88px}button{background:#246bc2;border:0;font-weight:750;cursor:pointer;padding:10px 18px}
button:hover{background:#3180dc}button:disabled{opacity:.55;cursor:wait}
.presets button{background:#223144;padding:7px 11px;font-weight:600}
pre{white-space:pre-wrap;word-break:break-word;min-height:170px;margin:0;line-height:1.7;font-family:inherit;font-size:16px}
.meter{display:grid;grid-template-columns:auto 1fr;gap:7px 13px;color:var(--muted)}
.meter strong{color:var(--ink)}.ok{color:var(--green)}.note{font-size:13px;color:var(--muted);margin-top:12px}
@media(max-width:680px){body{margin-top:22px}.row{align-items:flex-start}label{width:46%}}
</style>
</head>
<body>
<h1>GLIM60 문장 생성실</h1>
<div class="sub" id="meta">정식 체크포인트를 깨우는 중…</div>

<section class="panel">
  <textarea id="prompt">오늘 연구실에서 우리는</textarea>
  <div class="row presets">
    <button data-preset="steady">차분하게</button>
    <button data-preset="balanced">균형 있게</button>
    <button data-preset="wild">조금 모험</button>
  </div>
  <div class="row">
    <label>뽑기 <select id="mode"><option value="sample">표본</option><option value="greedy">탐욕</option></select></label>
    <label>온도 <input id="temperature" type="number" value="0.75" min="0.05" max="2" step="0.05"></label>
    <label>상위 K <input id="top_k" type="number" value="32" min="1" max="2561"></label>
    <label>길이 <input id="max_new" type="number" value="160" min="1" max="512"></label>
    <label>씨앗 <input id="seed" type="number" value="21000"></label>
    <button id="run">문장 잇기</button>
  </div>
</section>

<section class="panel">
  <pre id="output">여기에 이어진 문장이 나와.</pre>
</section>

<section class="panel">
  <div class="meter">
    <span>유한 역할 읽기</span><strong id="role">아직 안 읽음</strong>
    <span>장부 점수</span><strong id="score">—</strong>
    <span>읽기 경로</span><strong id="path">—</strong>
    <span>생성 시간</span><strong id="elapsed">—</strong>
  </div>
  <div class="note">역할선은 문장을 한 번 읽고 바로 지워. 생성 글줄에 몰래 양념을 붓지 않는 GLIM60 정식 구조야.</div>
</section>

<script>
const $=id=>document.getElementById(id);
fetch('/api/metadata').then(r=>r.json()).then(d=>{
  $('meta').textContent=`${d.model} · ${d.device} · BPC 회귀 ${d.bpc_regression} · 역할 정확도 ${d.role_accuracy}`;
}).catch(e=>{$('meta').textContent='모델 정보 읽기 실패: '+e});

const presets={
  steady:{temperature:.55,top_k:18},
  balanced:{temperature:.75,top_k:32},
  wild:{temperature:.95,top_k:60}
};
document.querySelectorAll('[data-preset]').forEach(b=>b.onclick=()=>{
  const p=presets[b.dataset.preset];$('mode').value='sample';
  $('temperature').value=p.temperature;$('top_k').value=p.top_k;
});

$('run').onclick=async()=>{
  const button=$('run');button.disabled=true;$('output').textContent='글림이 문장 그물을 던지는 중…';
  try{
    const body={
      prompt:$('prompt').value,mode:$('mode').value,
      temperature:Number($('temperature').value),top_k:Number($('top_k').value),
      max_new:Number($('max_new').value),seed:Number($('seed').value)
    };
    const r=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const d=await r.json();if(!r.ok)throw new Error(d.error||'생성 실패');
    $('output').textContent=d.prompt+d.continuation;
    if(d.finite_role_read.abstained){
      $('role').textContent='판정 보류 · 장부 근거 없음';$('role').className='';
    }else{
      $('role').textContent=d.finite_role_read.role_bit===1?'1 · 행위자 쪽':'0 · 대상 쪽';
      $('role').className='ok';
    }
    $('score').textContent=d.finite_role_read.score.toFixed(6)+` · 근거 ${d.finite_role_read.evidence_hits}조각`;
    $('path').textContent=d.finite_role_read.address_layer==='fallback'
      ?'청결 장부 안전판'
      :`60G ${d.finite_role_read.address_layer} 주소`;
    $('elapsed').textContent=d.elapsed_seconds.toFixed(2)+'초';
  }catch(e){$('output').textContent=String(e)}
  finally{button.disabled=false}
};
</script>
</body>
</html>"""


def 파일해시(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Runtime:
    def __init__(self, checkpoint: Path, role_links: Path) -> None:
        self.checkpoint = checkpoint
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("experiment_name") != 실험이름:
            raise AssertionError("GLIM60 정식 체크포인트 이름이 아니야")
        metadata = payload.get("metadata", {})
        if not metadata.get("completed"):
            raise AssertionError("완주 봉인이 없는 체크포인트야")
        if metadata.get("integration_experiment") != 실험이름:
            raise AssertionError("통합 실험 이름이 체크포인트와 갈라졌어")
        if payload.get("language_path") != "GLIM50_EXACT":
            raise AssertionError("언어 경로가 GLIM50 exact가 아니야")
        if payload.get("role_path") != "55F_DIRECT_FINITE_READ_ERASE":
            raise AssertionError("55F 유한 읽기선이 아니야")
        if int(metadata.get("persistent_addition", -1)) != 0:
            raise AssertionError("지속 덧셈 0 봉인이 깨졌어")

        state = payload["model_state"]
        self.model = glim60.GLIM60LanguageModel(state["glim_emb.struct_table"])
        self.model.load_state_dict(state, strict=True)
        ceiling = float(metadata["decay_ceiling_w"])
        for block in self.model.blocks:
            block.tm.decay_w_max = ceiling
        self.model.to(self.device).float().eval()

        self.chars = list(payload["vocab_chars"])
        role_asset = json.loads(role_links.read_text(encoding="utf-8"))
        if role_asset.get("experiment_name") != role60g.실험이름:
            raise AssertionError("GLIM60G 역할주소 자산 이름이 아니야")
        if role_asset.get("checkpoint_experiment") != payload["experiment_name"]:
            raise AssertionError("역할주소와 체크포인트 몸통이 갈라졌어")
        if not all(role_asset.get("gates", {}).values()):
            raise AssertionError("GLIM60G 통과 관문이 완결되지 않았어")
        self.role_book = {
            "exact": role_asset["exact"],
            "alias": role_asset["alias"],
            "core": role_asset["core"],
            "conflicts": role_asset["conflicts"],
            "provenance": role_asset["provenance"],
        }
        self.ledger = {
            str(key): float(value) for key, value in payload["ledger"].items()
        }
        self.fragment_lengths = tuple(
            int(value) for value in payload["fragment_lengths"]
        )
        self.ledger_span = int(payload["ledger_span"])
        audit = metadata["audit_results"]
        self.metadata = {
            "model": 실험이름,
            "device": str(self.device),
            "checkpoint": checkpoint.name,
            "checkpoint_sha256": 파일해시(checkpoint),
            "bpc_regression": float(audit["bpc_regression"]),
            "role_accuracy": float(audit["roles"]["aligned_accuracy"]),
            "role_gain": float(audit["roles"]["gain_over_baseline"]),
            "role_reader": role60g.실험이름,
            "persistent_addition": 0,
        }
        self.lock = threading.Lock()

    def run(self, request: dict) -> dict:
        prompt = request.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("시작 문장이 비어 있어")
        mode = request.get("mode", "sample")
        if mode not in {"sample", "greedy"}:
            raise ValueError("지원하지 않는 생성법이야")
        max_new = min(512, max(1, int(request.get("max_new", 160))))
        temperature = min(2.0, max(0.05, float(request.get("temperature", 0.75))))
        top_k = min(len(self.chars) + 1, max(1, int(request.get("top_k", 32))))
        seed = int(request.get("seed", 21000))
        started = time.perf_counter()
        with self.lock:
            continuation = glim60.문장생성(
                self.model,
                prompt,
                self.chars,
                max_new,
                0.0 if mode == "greedy" else temperature,
                0 if mode == "greedy" else top_k,
                seed,
                self.device,
            )
            role_read = role60g.세층역할읽기(
                prompt,
                self.role_book,
                self.ledger,
                self.fragment_lengths,
                self.ledger_span,
            )
        return {
            "prompt": prompt,
            "continuation": continuation,
            "mode": mode,
            "seed": seed,
            "finite_role_read": role_read,
            "persistent_role_state": 0,
            "elapsed_seconds": time.perf_counter() - started,
        }


def make_handler(runtime: Runtime):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format_string, *args):
            print(f"[HTTP] {self.address_string()} {format_string % args}", flush=True)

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
                self.send_json({"ok": True, **runtime.metadata})
            elif path == "/api/metadata":
                self.send_json(runtime.metadata)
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
    parser.add_argument("--checkpoint", default="glim_60_role_lane_only.pt")
    parser.add_argument(
        "--role-links",
        default="glim_60g_hierarchical_role_addresses.json",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8776)
    args = parser.parse_args()
    runtime = Runtime(
        Path(args.checkpoint).resolve(),
        Path(args.role_links).resolve(),
    )
    print(
        f"[MODEL] {실험이름} device={runtime.device} "
        f"sha256={runtime.metadata['checkpoint_sha256']}",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"[URL] http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
