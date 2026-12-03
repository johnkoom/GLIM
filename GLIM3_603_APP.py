#!/usr/bin/env python3
"""Local A/B web app for GLIM3 101+FIX versus GLIM3 603 successor memory."""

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

import GLIM3_101_100M_200M_EP1_COLAB as core
from GLIM3_101_GENERATE_LOCAL import (
    autocast_context,
    load_checkpoint,
    repeated_ngram_ratio,
    seed_everything,
    verify_full_step,
)
from GLIM3_600_APP import choose_fixed_token, generate_fixed


DEFAULT_CHECKPOINT = "glim3_101_100m_ep1_final.pt"
MEMORY_MIN_LAG = 4
MEMORY_QUALITY = 0.60
MEMORY_MARGIN = 0.0
MEMORY_SCALE = 1.0 / 4.0


@torch.inference_mode()
def generate_successor_memory(
    model,
    prompt: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
    max_new: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> dict:
    if not prompt:
        raise ValueError("프롬프트가 비어 있어")
    seed_everything(seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    recurrent = None
    logits = None
    unknown_count = 0
    token_ids: list[int] = []
    state_history: list[torch.Tensor] = []
    memory_reads = 0
    memory_queries = 0
    quality_sum = 0.0
    started = time.perf_counter()

    with autocast_context(device):
        prototypes, frame_bias = model.output_register()

    def advance(token_id: int):
        nonlocal recurrent, memory_reads, memory_queries, quality_sum
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with autocast_context(device):
            base_logits, recurrent, state = model.step_token(token, recurrent)
        state = state[0]
        state_history.append(state)
        current_index = len(state_history) - 1
        if current_index < MEMORY_MIN_LAG:
            return base_logits

        memory_queries += 1
        last_key_index = current_index - MEMORY_MIN_LAG
        keys = torch.stack(state_history[: last_key_index + 1], dim=0)
        query_bits = core.hard_sign(state).float()
        key_bits = core.hard_sign(keys).float()
        similarities = torch.mv(key_bits, query_bits) / model.dim
        best_value, best_index_tensor = similarities.max(dim=0)
        best_index = int(best_index_tensor)
        if similarities.numel() >= 2:
            top_two = torch.topk(similarities, k=2).values
            margin = float(top_two[0] - top_two[1])
        else:
            margin = float("inf")
        quality = float(best_value)
        quality_sum += quality
        if quality < MEMORY_QUALITY or margin < MEMORY_MARGIN:
            return base_logits

        successor_index = best_index + 1
        if successor_index > current_index:
            raise AssertionError("603 successor memory leaked the future")
        successor_token = token_ids[successor_index]
        retrieved = prototypes[successor_token]
        mixed = core.fixed_word(state + MEMORY_SCALE * retrieved)
        with autocast_context(device):
            memory_logits = torch.matmul(mixed, prototypes.transpose(0, 1))
            memory_logits = memory_logits / core.power_of_two_divisor(model.dim)
            memory_logits = (
                memory_logits
                + frame_bias
                + model.output_mask.to(memory_logits.dtype)
            )
        memory_reads += 1
        return memory_logits.unsqueeze(0)

    for character in prompt:
        token_id = char_to_id.get(character, 0)
        token_ids.append(token_id)
        unknown_count += int(token_id == 0)
        logits = advance(token_id)

    continuation: list[str] = []
    for _ in range(max_new):
        token_id = choose_fixed_token(
            logits[0], token_ids, temperature, top_k, generator
        )
        token_ids.append(token_id)
        continuation.append(id_to_char.get(token_id, ""))
        logits = advance(token_id)

    elapsed = time.perf_counter() - started
    text = "".join(continuation)
    return {
        "continuation": text,
        "elapsed_seconds": elapsed,
        "characters_per_second": len(text) / max(elapsed, 1e-9),
        "prompt_unknown_characters": unknown_count,
        "repeat4": repeated_ngram_ratio(text),
        "seed": seed,
        "memory_reads": memory_reads,
        "memory_queries": memory_queries,
        "memory_read_rate": memory_reads / max(memory_queries, 1),
        "memory_mean_quality": quality_sum / max(memory_queries, 1),
    }


class Runtime:
    def __init__(self, checkpoint: Path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.metadata, self.char_to_id, self.id_to_char = load_checkpoint(
            checkpoint, self.device
        )
        self.verification = verify_full_step(
            self.model, len(self.char_to_id), self.device
        )
        self.model.eval()
        self.lock = threading.Lock()

    def metadata_response(self):
        return {
            **self.metadata,
            "app": "GLIM3_603",
            "device": torch.cuda.get_device_name(0)
            if self.device.type == "cuda"
            else "CPU",
            "memory_min_lag": MEMORY_MIN_LAG,
            "memory_quality": MEMORY_QUALITY,
            "memory_scale": MEMORY_SCALE,
        }

    def run(self, request):
        prompt = request.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("프롬프트가 비어 있어")
        if len(prompt) > 2048:
            raise ValueError("프롬프트는 2048자 이하로 넣어줘")
        mode = request.get("mode", "sample")
        if mode not in {"sample", "greedy"}:
            raise ValueError("지원하지 않는 생성 모드야")
        max_new = min(512, max(1, int(request.get("max_new", 160))))
        temperature = min(2.0, max(0.05, float(request.get("temperature", 0.85))))
        top_k = min(
            len(self.char_to_id) - 1, max(1, int(request.get("top_k", 40)))
        )
        seed = min(2_147_483_647, max(0, int(request.get("seed", 3101))))
        active_temperature = 0.0 if mode == "greedy" else temperature
        active_top_k = 1 if mode == "greedy" else top_k

        with self.lock:
            base = generate_fixed(
                self.model,
                prompt,
                self.char_to_id,
                self.id_to_char,
                self.device,
                max_new,
                active_temperature,
                active_top_k,
                seed,
            )
            memory = generate_successor_memory(
                self.model,
                prompt,
                self.char_to_id,
                self.id_to_char,
                self.device,
                max_new,
                active_temperature,
                active_top_k,
                seed,
            )
        return {"prompt": prompt, "mode": mode, "base": base, "memory": memory}


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GLIM3 603</title>
<style>
:root{color-scheme:dark;--bg:#0d1017;--card:#171c27;--line:#2a3243;--text:#edf2ff;--muted:#93a0b8;--accent:#83e7b5;--blue:#8ab4ff}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at top,#182235,var(--bg) 45%);color:var(--text);font:15px/1.55 system-ui,sans-serif}.shell{max-width:1180px;margin:36px auto;padding:0 20px}h1{margin:0;font-size:28px}.sub{color:var(--muted);margin:4px 0 24px}.card{background:rgba(23,28,39,.95);border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:0 18px 60px #0005}textarea{width:100%;min-height:110px;resize:vertical;background:#0c1018;border:1px solid var(--line);border-radius:12px;color:var(--text);padding:14px;font:16px/1.6 inherit}.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin-top:14px}.field{display:grid;gap:5px;color:var(--muted);font-size:12px}.field input,.field select{width:110px;background:#0c1018;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:9px}button{border:0;border-radius:10px;background:var(--accent);color:#062014;font-weight:800;padding:11px 22px;cursor:pointer}button:disabled{opacity:.45}.status{margin-left:auto;color:var(--muted)}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}.output{min-height:300px;white-space:pre-wrap;word-break:break-word;font-size:16px}.head{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}.tag{font-weight:800}.a{color:var(--blue)}.b{color:var(--accent)}.meta{color:var(--muted);font-size:12px}@media(max-width:760px){.grid{grid-template-columns:1fr}.status{width:100%;margin:0}}
</style></head><body><main class="shell">
<h1>GLIM3 603 · 이진 후속기억</h1><div class="sub">A는 101+FIX, B는 603+FIX. 같은 시드로 자유생성 비교.</div>
<section class="card"><textarea id="prompt">인공지능이 긴 문맥을 기억하려면</textarea><div class="controls">
<label class="field">모드<select id="mode"><option value="sample">샘플</option><option value="greedy">그리디</option></select></label>
<label class="field">길이<input id="length" type="number" value="160" min="1" max="512"></label>
<label class="field">온도<input id="temp" type="number" value="0.85" min="0.05" max="2" step="0.05"></label>
<label class="field">Top-k<input id="topk" type="number" value="40" min="1" max="2560"></label>
<label class="field">시드<input id="seed" type="number" value="3101" min="0"></label>
<button id="go">같이 생성</button><span class="status" id="status">준비 중</span></div></section>
<section class="grid"><article class="card"><div class="head"><span class="tag a">A · 101 + FIX</span><span class="meta" id="metaA"></span></div><div class="output" id="outA">대기 중</div></article>
<article class="card"><div class="head"><span class="tag b">B · 603 후속기억 + FIX</span><span class="meta" id="metaB"></span></div><div class="output" id="outB">대기 중</div></article></section>
</main><script>
const $=id=>document.getElementById(id); async function boot(){const r=await fetch('/api/metadata');const m=await r.json();$('status').textContent=`${m.device} · BPC ${m.validation_bpc.toFixed(4)}`}
$('go').onclick=async()=>{const b=$('go');b.disabled=true;$('status').textContent='두 문장 생성 중…';try{const body={prompt:$('prompt').value,mode:$('mode').value,max_new:+$('length').value,temperature:+$('temp').value,top_k:+$('topk').value,seed:+$('seed').value};const r=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const d=await r.json();if(!r.ok)throw Error(d.error||'생성 실패');$('outA').textContent=d.prompt+d.base.continuation;$('outB').textContent=d.prompt+d.memory.continuation;$('metaA').textContent=`repeat4 ${d.base.repeat4.toFixed(3)} · ${d.base.elapsed_seconds.toFixed(1)}초`;$('metaB').textContent=`repeat4 ${d.memory.repeat4.toFixed(3)} · 기억 ${Math.round(d.memory.memory_read_rate*100)}% · ${d.memory.elapsed_seconds.toFixed(1)}초`;$('status').textContent='완료';}catch(e){$('status').textContent=e.message}finally{b.disabled=false}};boot().catch(()=>{$('status').textContent='연결 실패'});
</script></body></html>"""


def make_handler(runtime: Runtime):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GLIM3-603/1.0"

        def log_message(self, fmt, *args):
            print(f"[HTTP] {self.address_string()} {fmt % args}", flush=True)

        def send_bytes(self, body, content_type, status=HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status=HTTPStatus.OK):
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
                self.send_json({"ok": True, "model": "GLIM3_603"})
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
                print(f"[ERROR] {type(error).__name__}: {error}", flush=True)
                self.send_json(
                    {"error": f"생성 오류: {type(error).__name__}: {error}"},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args, _ = parser.parse_known_args()
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    print(f"[LOAD] {checkpoint}", flush=True)
    runtime = Runtime(checkpoint)
    print(
        f"[MODEL] GLIM3_603 strict-load=PASS "
        f"BPC={runtime.metadata['validation_bpc']:.4f} "
        f"lag={MEMORY_MIN_LAG} quality={MEMORY_QUALITY} scale={MEMORY_SCALE}",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"[URL] http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
