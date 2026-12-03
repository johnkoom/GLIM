#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local generation web app for GLIM116/120 xLSTM checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import torch

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113
import GLIM_116_XLSTM_2G_LOOK_COLAB as g116


DEFAULT_CHECKPOINT = Path(r"G:\내 드라이브\GLIM116\glim_116_xlstm_2g.pt")
DEFAULT_RESULTS = Path(r"G:\내 드라이브\GLIM116\glim_116_xlstm_2g_look_results.json")
DEFAULT_PORT = 8768
DEFAULT_REPEAT_PENALTY = 1.10
DEFAULT_NO_REPEAT_NGRAM_SIZE = 4


def repeat_ngram_ratio(text: str, n: int = 4) -> float:
    grams = [text[i : i + n] for i in range(max(0, len(text) - n + 1))]
    return 1.0 - len(set(grams)) / max(1, len(grams))


def banned_next_tokens(token_ids: list[int], n: int) -> set[int]:
    """Return tokens that would recreate an n-gram already in the history."""
    if n <= 0 or len(token_ids) < n - 1:
        return set()
    prefix = token_ids[-(n - 1) :] if n > 1 else []
    banned: set[int] = set()
    for start in range(max(0, len(token_ids) - n + 1)):
        if token_ids[start : start + n - 1] == prefix:
            banned.add(token_ids[start + n - 1])
    return banned


class Runtime:
    def __init__(self, checkpoint: Path, results: Path) -> None:
        self.checkpoint = checkpoint
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        pack = torch.load(checkpoint, map_location="cpu", weights_only=False)
        required = {"model", "chars", "seq", "step"}
        if not required.issubset(pack):
            raise RuntimeError(f"116 체크포인트 형식이 아니야: {sorted(pack)}")
        self.chars = list(pack["chars"])
        self.seq_len = int(pack["seq"])
        self.step = int(pack["step"])
        self.params = int(pack.get("params", 0))
        state = pack["model"]
        del pack

        block_indices = sorted(
            {
                int(key.split(".")[2])
                for key in state
                if key.startswith("stack.blocks.") and key.split(".")[2].isdigit()
            }
        )
        if not block_indices or block_indices != list(range(len(block_indices))):
            raise RuntimeError("xLSTM 블록 수를 체크포인트에서 읽지 못했어")
        self.layers = len(block_indices)
        extra_blocks = self.layers - g61.N_LAYERS
        if extra_blocks < 0:
            raise RuntimeError(f"지원하지 않는 xLSTM 층수야: {self.layers}")
        self.model_name = (
            "GLIM120 xLSTM" if self.layers == 12
            else "GLIM116 xLSTM" if self.layers == 6
            else f"GLIM xLSTM L{self.layers}"
        )

        self.char_to_id = {character: index for index, character in enumerate(self.chars)}
        self.id_to_char = {
            index: character
            for index, character in enumerate(self.chars)
            if index != 0
        }
        g62.USE_BF16 = True
        g116._seq고정(self.seq_len)
        table = g62.구조표만들기(self.chars, "bits58")
        self.model = g113.MixerXLSTM(
            table,
            self.seq_len,
            g116.XLSTM_HEADS,
            extra_blocks,
            g116.XLSTM_FF,
        )
        self.model.load_state_dict(state, strict=True)
        del state, table
        gc.collect()
        self.model.to(self.device).eval()
        self.lock = threading.Lock()

        self.metrics: dict = {}
        if results.is_file():
            try:
                result_pack = json.loads(results.read_text(encoding="utf-8"))
                self.metrics = dict(result_pack.get("metrics") or {})
            except (OSError, json.JSONDecodeError, TypeError):
                pass

    def metadata(self) -> dict:
        return {
            "app": self.model_name,
            "checkpoint": str(self.checkpoint),
            "step": self.step,
            "seq_len": self.seq_len,
            "layers": self.layers,
            "vocab": len(self.chars),
            "params": self.params,
            "metrics": self.metrics,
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
            raise ValueError("모드는 sample 또는 greedy야")
        max_new = min(512, max(1, int(request.get("max_new", 160))))
        temperature = min(2.0, max(0.05, float(request.get("temperature", 0.75))))
        top_k = min(len(self.chars), max(1, int(request.get("top_k", 32))))
        seed = min(2_147_483_647, max(0, int(request.get("seed", 21000))))
        repeat_penalty = min(
            2.0,
            max(1.0, float(request.get("repeat_penalty", DEFAULT_REPEAT_PENALTY))),
        )
        no_repeat_ngram_size = int(
            request.get("no_repeat_ngram_size", DEFAULT_NO_REPEAT_NGRAM_SIZE)
        )
        if no_repeat_ngram_size != 0 and not 2 <= no_repeat_ngram_size <= 16:
            raise ValueError("norep 크기는 0(끔) 또는 2~16이어야 해")

        ids = [self.char_to_id.get(character, 0) for character in prompt]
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
                if repeat_penalty > 1.0:
                    recent = torch.tensor(
                        sorted(set(ids[-128:])), dtype=torch.long, device=self.device
                    )
                    values = logits[recent]
                    logits[recent] = torch.where(
                        values >= 0,
                        values / repeat_penalty,
                        values * repeat_penalty,
                    )
                banned = banned_next_tokens(ids, no_repeat_ngram_size)
                if banned:
                    banned_tensor = torch.tensor(
                        sorted(banned), dtype=torch.long, device=self.device
                    )
                    logits[banned_tensor] = -torch.inf
                if mode == "greedy":
                    token = int(logits.argmax().item())
                else:
                    values, indices = torch.topk(logits / temperature, top_k)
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
            "repeat4": repeat_ngram_ratio(text),
            "elapsed_seconds": elapsed,
            "characters_per_second": len(text) / max(elapsed, 1e-9),
            "prompt_unknown_characters": unknown,
            "seed": seed,
            "temperature": temperature,
            "top_k": top_k,
            "repeat_penalty": repeat_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
        }


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GLIM xLSTM 문장 생성</title><style>
:root{color-scheme:dark;--bg:#0b1018;--card:#151c28;--line:#293449;--text:#edf4ff;--muted:#91a0b8;--accent:#82e8ff}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at top,#172d3f,var(--bg) 48%);color:var(--text);font:15px/1.55 system-ui,sans-serif}.shell{max-width:980px;margin:34px auto;padding:0 20px}h1{margin:0;font-size:28px}.sub{color:var(--muted);margin:4px 0 20px}.presets{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px}.presets button{background:#202b3d;color:var(--text);padding:7px 10px;font-weight:600}.card{background:rgba(21,28,40,.97);border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:0 18px 60px #0005}textarea{width:100%;min-height:110px;resize:vertical;background:#0a0f18;border:1px solid var(--line);border-radius:12px;color:var(--text);padding:14px;font:16px/1.6 inherit}.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin-top:14px}.field{display:grid;gap:5px;color:var(--muted);font-size:12px}.field input,.field select{width:105px;background:#0a0f18;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:9px}button{border:0;border-radius:10px;background:var(--accent);color:#04202a;font-weight:800;padding:11px 22px;cursor:pointer}button:disabled{opacity:.45}.status{margin-left:auto;color:var(--muted)}.result{margin-top:16px}.output{min-height:280px;white-space:pre-wrap;word-break:break-word;font-size:17px}.meta{color:var(--muted);font-size:12px;margin-bottom:12px}@media(max-width:760px){.status{width:100%;margin:0}}
</style></head><body><main class="shell">
<h1 id="title">GLIM xLSTM · 문장 생성</h1><div class="sub" id="model">체크포인트 읽는 중</div>
<div class="sub">기본 디코드: sample T0.75 · top-k 32 · 반복억제 1.1 · 4그램 재사용 금지. 상식 칸은 코퍼스 밖 스트레스 테스트다.</div>
<div class="presets"><button data-p="오늘 연구실에서 우리는">연구실</button><button data-p="사람이 언어의 의미를 이해한다는 것은">언어 의미</button><button data-p="인공지능이 긴 문맥을 기억하려면">긴 문맥</button><button data-p="옛날 어느 작은 마을에">이야기</button><button data-p="어제 시장에서">시장</button><button data-p="서울의 날씨는">날씨</button><button data-p="철수는 책을 읽고">철수</button><button data-p="한국의 수도는">상식(OOD)</button></div>
<section class="card"><textarea id="prompt">인공지능이 긴 문맥을 기억하려면</textarea><div class="controls">
<label class="field">모드<select id="mode"><option value="sample">샘플</option><option value="greedy">그리디</option></select></label>
<label class="field">길이<input id="length" type="number" value="160" min="1" max="512"></label>
<label class="field">온도<input id="temp" type="number" value="0.75" min="0.05" max="2" step="0.05"></label>
<label class="field">Top-k<input id="topk" type="number" value="32" min="1" max="3000"></label>
<label class="field">반복억제<input id="penalty" type="number" value="1.10" min="1" max="2" step="0.05"></label>
<label class="field">4그램 금지<input id="norep4" type="checkbox" checked></label>
<label class="field">시드<input id="seed" type="number" value="21000" min="0"></label>
<button id="go">생성</button><span class="status" id="status">준비 중</span></div></section>
<section class="card result"><div class="meta" id="meta"></div><div class="output" id="output">대기 중</div></section>
</main><script>
const $=id=>document.getElementById(id);document.querySelectorAll('[data-p]').forEach(b=>b.onclick=()=>{$('prompt').value=b.dataset.p});
async function boot(){const r=await fetch('/api/metadata');const m=await r.json();const b=m.metrics.bpc==null?'':` · BPC ${m.metrics.bpc.toFixed(4)}`;$('title').textContent=`${m.app} · 문장 생성`;$('model').textContent=`step ${m.step.toLocaleString()}${b} · L${m.layers} · T${m.seq_len} · ${(m.params/1e6).toFixed(1)}M · ${m.device}`;$('status').textContent='준비 완료'}
$('go').onclick=async()=>{const b=$('go');b.disabled=true;$('status').textContent='생성 중…';try{const body={prompt:$('prompt').value,mode:$('mode').value,max_new:+$('length').value,temperature:+$('temp').value,top_k:+$('topk').value,repeat_penalty:+$('penalty').value,no_repeat_ngram_size:$('norep4').checked?4:0,seed:+$('seed').value};const r=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const d=await r.json();if(!r.ok)throw Error(d.error||'생성 실패');$('output').textContent=d.prompt+d.continuation;$('meta').textContent=`T ${body.temperature} · k ${body.top_k} · seed ${d.seed} · repeat4 ${d.repeat4.toFixed(3)} · ${d.elapsed_seconds.toFixed(1)}초 · ${d.characters_per_second.toFixed(1)}자/초 · OOV ${d.prompt_unknown_characters} · 반복억제 ${d.repeat_penalty.toFixed(2)} · norep${d.no_repeat_ngram_size||'끔'}`;$('status').textContent='완료';}catch(e){$('status').textContent=e.message}finally{b.disabled=false}};boot().catch(e=>{$('status').textContent=e.message});
</script></body></html>"""


def make_handler(runtime: Runtime):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GLIM-xLSTM/1.1"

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
                self.send_json({"ok": True, "model": runtime.model_name})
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
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args, _ = parser.parse_known_args()
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    print(f"[LOAD] {checkpoint}", flush=True)
    runtime = Runtime(checkpoint, Path(args.results).resolve())
    metadata = runtime.metadata()
    bpc = metadata["metrics"].get("bpc")
    print(
        f"[MODEL] {metadata['app']} step={metadata['step']} "
        f"BPC={bpc if bpc is not None else 'n/a'} L={metadata['layers']} "
        f"T={metadata['seq_len']} device={metadata['device']}",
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
