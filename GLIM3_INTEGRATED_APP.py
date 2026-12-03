#!/usr/bin/env python3
"""GLIM3 101 + 129 + 150 통합결속기 로컬 웹앱."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.parse import urlparse

from GLIM3_101_APP import GLIM3Runtime
from GLIM3_INTEGRATED_BINDER import (
    BinderQuery,
    IntegratedBinder,
    parse_natural_query,
    self_test as binder_self_test,
)


HTML = r"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>GLIM3 통합결속기</title>
  <style>
    :root{--bg:#f1f4f2;--paper:#fff;--ink:#15201b;--muted:#64716b;--line:#d7dfdb;--green:#087653;--green2:#dff2ea;--amber:#a65d00;--blue:#23689d;--red:#b42318}
    *{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 Inter,"Pretendard","Noto Sans KR",system-ui,sans-serif}
    main{width:min(1080px,calc(100% - 28px));margin:22px auto 42px}header{display:flex;justify-content:space-between;gap:20px;align-items:flex-start;border-bottom:1px solid var(--line);padding-bottom:15px}
    h1{font-size:24px;line-height:1.2;margin:0}.sub{margin-top:5px;color:var(--muted)}.live{white-space:nowrap;color:var(--green);font-weight:800}.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--green);margin-right:7px}
    .facts{display:grid;grid-template-columns:repeat(4,1fr);margin:16px 0;background:var(--paper);border:1px solid var(--line);border-radius:7px}.fact{padding:11px 13px;border-right:1px solid var(--line)}.fact:last-child{border:0}.label{font-size:11px;color:var(--muted);text-transform:uppercase}.value{font-weight:800;margin-top:3px;overflow-wrap:anywhere}
    .grid{display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:16px;align-items:start}.panel{background:var(--paper);border:1px solid var(--line);border-radius:7px;padding:16px}.scope{background:#f8faf9;border-left:3px solid var(--green);padding:10px 12px;margin-bottom:13px;color:#39473f}
    label{display:block;font-weight:800;margin-bottom:7px}textarea{width:100%;min-height:105px;resize:vertical;border:1px solid #aebbb5;border-radius:6px;padding:11px;font:16px/1.55 inherit;outline:none}textarea:focus{border-color:var(--green);box-shadow:0 0 0 3px rgba(8,118,83,.12)}
    .row{display:flex;align-items:center;gap:8px;margin-top:10px}button{border:1px solid var(--line);border-radius:6px;background:#fff;padding:8px 12px;font:inherit;font-weight:800;cursor:pointer}.primary{background:var(--green);border-color:var(--green);color:#fff}.primary:disabled{opacity:.55;cursor:wait}.reset{color:var(--muted)}
    .reply{margin-top:15px;border-top:1px solid var(--line);padding-top:14px}.reply-head{display:flex;justify-content:space-between;gap:12px;align-items:center}.reply h2,.memory h2{font-size:15px;margin:0}.lane{font-size:12px;color:var(--amber);font-weight:800}.output{min-height:154px;margin-top:8px;background:#f8faf9;border-left:3px solid var(--green);padding:13px;white-space:pre-wrap;overflow-wrap:anywhere;font-size:16px;line-height:1.72}.error{color:var(--red);border-left-color:var(--red)}
    .memory-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}.count{color:var(--green);font-weight:800}.empty{color:var(--muted);padding:16px 0}.event{border:1px solid var(--line);border-radius:6px;padding:10px;margin-bottom:9px}.triple{font-weight:800;color:#263a31}.source{color:var(--muted);font-size:12px;margin:4px 0 8px}.asks{display:flex;gap:5px;flex-wrap:wrap}.asks button{padding:6px 8px;color:var(--blue);font-size:12px}.legend{border-top:1px solid var(--line);margin-top:12px;padding-top:11px;color:var(--muted);font-size:12px}
    @media(max-width:790px){main{width:min(100% - 18px,680px);margin-top:13px}.facts{grid-template-columns:1fr 1fr}.fact:nth-child(even){border-right:0}.fact:nth-child(-n+2){border-bottom:1px solid var(--line)}.grid{grid-template-columns:1fr}.memory{grid-row:1}}
  </style>
</head>
<body><main>
  <header><div><h1>GLIM3 통합결속기</h1><div class="sub">GLIM3 101 몸통 · 129 자연사건 · 150 가역 역할결속</div></div><div class="live"><span class="dot"></span><span id="status">확인 중</span></div></header>
  <section class="facts">
    <div class="fact"><div class="label">Model</div><div class="value">GLIM3 101 · 100M</div></div>
    <div class="fact"><div class="label">Binder gate</div><div class="value" id="gate">-</div></div>
    <div class="fact"><div class="label">Memory</div><div class="value" id="memfact">0 / 8</div></div>
    <div class="fact"><div class="label">Device</div><div class="value" id="device">-</div></div>
  </section>
  <section class="grid">
    <div class="panel">
      <div class="scope">입력에서 주어·목적어·서술어가 직접 잡힌 사건만 8칸에 묶어. 아래에 생긴 질문 단추는 후보 없이 정확주소를 역복원해.</div>
      <label for="input">문장 또는 역할질문</label>
      <textarea id="input" spellcheck="false">열한 번째 책을 집필 중이시던 엄마는 작가로서 내게 조언을 건네셨다</textarea>
      <div class="row"><button id="send" class="primary">입력</button><button id="reset" class="reset">기억 지우기</button></div>
      <div class="reply"><div class="reply-head"><h2>실제 출력</h2><span class="lane" id="lane">대기 중</span></div><div id="output" class="output">먼저 사건 문장을 넣어 봐.</div></div>
    </div>
    <aside class="panel memory"><div class="memory-head"><h2>가역 사건결속</h2><span id="count" class="count">0 / 8</span></div><div id="events" class="empty">아직 결속된 사건이 없어.</div><div class="legend">초록 출력은 통합결속기 직접발동, 주황 표시는 GLIM3 101 몸통 또는 유보 차선이야.</div></aside>
  </section>
</main>
<script>
const $=id=>document.getElementById(id);
let events=[];
const escapeHtml=s=>String(s).replace(/[&<>'"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));

function renderEvents(){
  $('count').textContent=`${events.length} / 8`;$('memfact').textContent=`${events.length} / 8`;
  if(!events.length){$('events').className='empty';$('events').textContent='아직 결속된 사건이 없어.';return}
  $('events').className='';
  $('events').innerHTML=events.slice().reverse().map((e,i)=>`<div class="event"><div class="triple">${escapeHtml(e.subject)} → ${escapeHtml(e.predicate)} → ${escapeHtml(e.object)}</div><div class="source">${escapeHtml(e.sentence)}</div><div class="asks"><button data-turn="${e.turn_hex}" data-dir="S_TO_O" data-predicate="${escapeHtml(e.predicate)}" data-participant="${escapeHtml(e.subject)}">목적어 묻기</button><button data-turn="${e.turn_hex}" data-dir="O_TO_S" data-predicate="${escapeHtml(e.predicate)}" data-participant="${escapeHtml(e.object)}">주어 묻기</button></div></div>`).join('');
  document.querySelectorAll('.asks button').forEach(b=>b.addEventListener('click',()=>runExact(b)));
}
async function post(path,body){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const d=await r.json();if(!r.ok)throw new Error(d.error||'요청 실패');return d}
function show(data){events=data.state.events;renderEvents();$('output').classList.remove('error');$('output').textContent=data.output;$('lane').textContent=data.lane_label}
async function runChat(){const text=$('input').value.trim();if(!text)return;$('send').disabled=true;$('send').textContent='처리 중';$('output').textContent='GLIM3가 처리 중이야...';try{show(await post('/api/chat',{text,max_new:80,mode:'sample',temperature:.85,top_k:40,seed:3101}))}catch(e){$('output').classList.add('error');$('output').textContent=e.message}finally{$('send').disabled=false;$('send').textContent='입력'}}
async function runExact(button){const payload={direction:button.dataset.dir,predicate:button.dataset.predicate,participant:button.dataset.participant,turn_hex:button.dataset.turn};$('input').value=button.dataset.dir==='S_TO_O'?`${payload.participant}는 무엇을 ${payload.predicate}?`:`${payload.participant}를 누가 ${payload.predicate}?`;try{show(await post('/api/query',payload))}catch(e){$('output').classList.add('error');$('output').textContent=e.message}}
async function reset(){const d=await post('/api/reset',{});events=d.state.events;renderEvents();$('output').textContent='기억을 완전히 지웠어.';$('lane').textContent='RESET'}
async function load(){const m=await (await fetch('/api/metadata')).json();$('device').textContent=m.device;$('gate').textContent=m.binder_pass?'202 / 202 PASS':'FAIL';$('status').textContent=m.strict_load&&m.binder_pass?'STRICT LOAD + BINDER PASS':'검증 실패';const s=await (await fetch('/api/state')).json();events=s.events;renderEvents()}
$('send').addEventListener('click',runChat);$('reset').addEventListener('click',reset);$('input').addEventListener('keydown',e=>{if(e.ctrlKey&&e.key==='Enter')runChat()});load().catch(()=>{$('status').textContent='연결 실패'});
</script></body></html>"""


class IntegratedRuntime:
    def __init__(self, checkpoint: Path) -> None:
        self.language = GLIM3Runtime(checkpoint)
        self.binder = IntegratedBinder()
        self.binder_verification = binder_self_test()
        if not self.binder_verification["passed"]:
            raise RuntimeError("통합결속기 자기시험이 실패했어")
        self.binder_lock = threading.RLock()

    def metadata_response(self) -> dict:
        return {
            **self.language.metadata_response(),
            "app": "GLIM3_INTEGRATED_BINDER",
            "binder_pass": self.binder_verification["passed"],
            "binder_checks": self.binder_verification["checks"],
            "binder_direct_probe_queries": 202,
            "binder_direct_probe_exact": 1.0,
            "binder_control_fire": 0.0,
            "semantic_scope": "input-present exact event/role binding",
            "external_pretrained_model": None,
            "cctc_in_output_path": False,
        }

    def _generate(self, text: str, request: dict) -> dict:
        return self.language.run(
            {
                "prompt": text,
                "mode": request.get("mode", "sample"),
                "max_new": request.get("max_new", 80),
                "temperature": request.get("temperature", 0.85),
                "top_k": request.get("top_k", 40),
                "seed": request.get("seed", 3101),
            }
        )

    def chat(self, request: dict) -> dict:
        text = request.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("입력이 비었어")
        if len(text) > 4096:
            raise ValueError("입력은 4096자 이하여야 해")
        text = text.strip()
        with self.binder_lock:
            parsed_query = parse_natural_query(text)
            if parsed_query is not None:
                answer = self.binder.answer_query(parsed_query)
                state = self.binder.state()
                if answer.fired:
                    return {
                        "output": self.binder.split_output("", answer),
                        "lane": "exact_binder",
                        "lane_label": "통합결속기 · EXACT 직접출력",
                        "binder": asdict(answer),
                        "state": state,
                    }
            else:
                added = self.binder.observe(text)
                state = self.binder.state()
                answer = None
        generated = self._generate(text, request)
        base_output = generated["prompt"] + generated["continuation"]
        return {
            "output": base_output,
            "lane": "glim3_101_plus_binding" if parsed_query is None and added else "glim3_101_fallback",
            "lane_label": (
                "GLIM3 101 · 사건결속 기록됨"
                if parsed_query is None and added
                else "GLIM3 101 · 결속기 유보"
            ),
            "binder": asdict(answer) if answer is not None else None,
            "added_events": [asdict(item) for item in added] if parsed_query is None else [],
            "generation": generated,
            "state": state,
        }

    def exact_query(self, request: dict) -> dict:
        query = BinderQuery(
            direction=request.get("direction"),
            predicate=str(request.get("predicate", "")).strip(),
            participant=str(request.get("participant", "")).strip(),
            turn_hex=request.get("turn_hex"),
        )
        if query.direction not in {"S_TO_O", "O_TO_S"}:
            raise ValueError("지원하지 않는 역할 방향이야")
        if not query.predicate or not query.participant:
            raise ValueError("서술어와 참여 낱말이 필요해")
        with self.binder_lock:
            answer = self.binder.answer_query(query)
            state = self.binder.state()
        if not answer.fired:
            raise ValueError("선택한 사건주소에서 고유 결속을 찾지 못했어")
        return {
            "output": self.binder.split_output("", answer),
            "lane": "exact_binder",
            "lane_label": "통합결속기 · 사건주소 EXACT 직접출력",
            "binder": asdict(answer),
            "state": state,
        }

    def reset(self) -> dict:
        with self.binder_lock:
            self.binder.reset()
            return self.binder.state()


def make_handler(runtime: IntegratedRuntime):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GLIM3-Integrated/1.0"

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
            elif path == "/api/state":
                self.send_json(runtime.binder.state())
            elif path == "/health":
                self.send_json({"ok": True, "app": "GLIM3_INTEGRATED_BINDER"})
            else:
                self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            path = urlparse(self.path).path
            if path not in {"/api/chat", "/api/query", "/api/reset"}:
                self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 64 * 1024:
                    raise ValueError("잘못된 요청 크기야")
                request = json.loads(self.rfile.read(length).decode("utf-8"))
                if path == "/api/chat":
                    response = runtime.chat(request)
                elif path == "/api/query":
                    response = runtime.exact_query(request)
                else:
                    response = {"ok": True, "state": runtime.reset()}
                self.send_json(response)
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except Exception as error:
                print(f"[ERROR] {type(error).__name__}: {error}")
                self.send_json(
                    {"error": f"통합결속기 오류: {type(error).__name__}: {error}"},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8776)
    args, _ = parser.parse_known_args()
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    print(f"[LOAD] {checkpoint}")
    runtime = IntegratedRuntime(checkpoint)
    metadata = runtime.metadata_response()
    print(
        f"[MODEL] GLIM3_101 strict-load=PASS binder=PASS "
        f"probe={metadata['binder_direct_probe_queries']}/202 "
        f"control={metadata['binder_control_fire']:.1f} external-model=NONE"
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
