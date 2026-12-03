from __future__ import annotations

import base64
import gzip
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_101_HGRN_2G_RWKV_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_101_HGRN_2G_RWKV_COLAB.py",
    "GLIM_101_HGRN_2G_RWKV_COLAB_CARD.md",
    "GLIM_61P_BACKBONE_TOURNAMENT.py",
    "GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR.py",
)

payloads = {}
for name in FILES:
    raw = (ROOT / name).read_bytes()
    payloads[name] = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "gzip_b64": base64.b64encode(gzip.compress(raw, compresslevel=9)).decode(),
    }

template = r'''# GLIM101 무하한 HGRN 대 RWKV - Colab 단일 셀
# 전체를 새 코드 셀 하나에 복붙하고 실행하면 돼.
from __future__ import annotations
import base64, gzip, hashlib, json, subprocess, sys, time
from pathlib import Path

WORK = Path("/content/glim101_hgrn_2g")
DRIVE = Path("/content/drive")
OUT = DRIVE / "MyDrive" / "GLIM101"
PAYLOADS = __PAYLOADS__

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(16*1024*1024), b""): h.update(b)
    return h.hexdigest()

def find(name, expected):
    common=[DRIVE/"MyDrive"/name, DRIVE/"MyDrive"/"GLIM50"/name, DRIVE/"MyDrive"/"GLIM"/name]
    for p in [x for x in common if x.is_file()] + list(DRIVE.rglob(name)):
        print("[검사]", p)
        if p.stat().st_size and sha(p)==expected: return p
    raise FileNotFoundError(name)

from google.colab import drive
drive.mount(str(DRIVE), force_remount=False)
WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
for name, item in PAYLOADS.items():
    raw=gzip.decompress(base64.b64decode(item["gzip_b64"]))
    assert hashlib.sha256(raw).hexdigest()==item["sha256"]
    (WORK/name).write_bytes(raw)

corpus=find("korean_corpus2.txt", "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440")
checkpoint=find("glim_50_finite_role_replay_2g_ep1.pt", "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3")
cmd=[sys.executable, str(WORK/"GLIM_101_HGRN_2G_RWKV_COLAB.py"), "--corpus", str(corpus),
     "--checkpoint", str(checkpoint), "--output-dir", str(OUT), "--hours", "3"]
print("[실행]", " ".join(cmd), flush=True)
p=subprocess.Popen(cmd, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
with (OUT/"GLIM101_RUN.log").open("w", encoding="utf-8") as log:
    for line in p.stdout:
        print(line, end=""); log.write(line); log.flush()
code=p.wait()
print("[종료]", code, "결과:", OUT)
if code: raise RuntimeError("GLIM101 실행 실패")
'''

OUTPUT.write_text(template.replace("__PAYLOADS__", repr(payloads)), encoding="utf-8", newline="\n")
print(OUTPUT)
print("sha256=", hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
print("bytes=", OUTPUT.stat().st_size)
