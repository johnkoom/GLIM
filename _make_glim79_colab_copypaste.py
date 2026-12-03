from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_79_AR58_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_79_AR58_FRAME_AUTOREGRESSIVE_DIRECT.py",
    "GLIM_79_AR58_FRAME_AUTOREGRESSIVE_DIRECT_CARD.md",
    "GLIM_61P_BACKBONE_TOURNAMENT.py",
    "glim_encoder.py",
)
ASSETS = {
    "glim_j_train.jsonl": "b24d2f1fcab24536774606f0f6b198aec647561e72f36cfbfdf7968d5b245737",
    "glim_50_finite_role_replay_2g_ep1.pt": "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


payloads: dict[str, dict[str, str]] = {}
for name in FILES:
    raw = (ROOT / name).read_bytes()
    payloads[name] = {
        "sha256": sha256(raw),
        "gzip_b64": base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii"),
    }

template = r'''# GLIM79 AR58 - Colab 단일 셀 복붙본
# 이 파일 전체를 Colab의 새 코드 셀 하나에 붙여넣고 실행하면 돼.
# Drive에서 등록 자료/체크포인트를 SHA256으로 찾아 검증한 뒤
# self-test -> CUDA preflight -> (통과할 때만) 공식 1% 직접판을 실행하고 ZIP을 내려받아.

from __future__ import annotations

import base64
import gzip
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

RUN_OFFICIAL_AFTER_PREFLIGHT = True
WORK = Path("/content/glim79_ar58")
DRIVE = Path("/content/drive")
MAIN = WORK / "GLIM_79_AR58_FRAME_AUTOREGRESSIVE_DIRECT.py"
PREFLIGHT = WORK / "GLIM79_PREFLIGHT.json"
RESULT = WORK / "GLIM79_RESULTS.json"
SELFTEST_LOG = WORK / "selftest.log"
PREFLIGHT_LOG = WORK / "preflight.log"
RUN_LOG = WORK / "run.log"
PAYLOADS = __PAYLOADS_JSON__
ASSETS = __ASSETS_JSON__


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def run_logged(label: str, cmd: list[str], log_path: Path) -> int:
    print(f"\n[{label}] {' '.join(cmd)}", flush=True)
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=WORK,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="backslashreplace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        rc = proc.wait()
    print(f"[{label}] exit={rc}, {time.time() - started:.1f}s", flush=True)
    return rc


def ensure_torch_251() -> None:
    try:
        current = importlib.metadata.version("torch").split("+")[0]
    except importlib.metadata.PackageNotFoundError:
        current = "missing"
    if current == "2.5.1":
        print("[환경] torch 2.5.1 확인")
        return
    print(f"[환경] torch {current} -> 등록 버전 2.5.1+cu121 설치")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade",
            "--force-reinstall",
            "torch==2.5.1",
            "--index-url",
            "https://download.pytorch.org/whl/cu121",
        ],
        check=True,
    )


def materialize_sources() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    for name, receipt in PAYLOADS.items():
        raw = gzip.decompress(base64.b64decode(receipt["gzip_b64"]))
        got = hashlib.sha256(raw).hexdigest()
        if got != receipt["sha256"]:
            raise RuntimeError(f"내장 파일 SHA 불일치: {name}")
        (WORK / name).write_bytes(raw)
        print(f"[내장복원] {name}  {got[:12]}...")


def find_registered_asset(name: str, expected_sha: str) -> Path:
    common = [
        DRIVE / "MyDrive" / name,
        DRIVE / "MyDrive" / "GLIM" / name,
        DRIVE / "MyDrive" / "글림파일들" / name,
        DRIVE / "MyDrive" / "Colab Notebooks" / name,
    ]
    seen: set[Path] = set()
    candidates = [p for p in common if p.is_file()]
    candidates.extend(DRIVE.rglob(name))
    for path in candidates:
        path = path.resolve()
        if path in seen:
            continue
        seen.add(path)
        print(f"[자산검사] {path}")
        if sha256_file(path) == expected_sha:
            print(f"[자산확정] {name}  {expected_sha[:12]}...")
            return path
    raise FileNotFoundError(
        f"Drive에서 등록 SHA의 {name}을 못 찾았어. "
        f"파일명을 그대로 두고 MyDrive에 올린 뒤 다시 실행해줘."
    )


def package_and_download(tag: str) -> Path:
    archive = WORK / f"GLIM79_{tag}.zip"
    include = [
        MAIN,
        WORK / "GLIM_79_AR58_FRAME_AUTOREGRESSIVE_DIRECT_CARD.md",
        WORK / "GLIM_61P_BACKBONE_TOURNAMENT.py",
        WORK / "glim_encoder.py",
        SELFTEST_LOG,
        PREFLIGHT_LOG,
        RUN_LOG,
        PREFLIGHT,
        RESULT,
    ]
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in include:
            if path.exists():
                zf.write(path, arcname=path.name)
    print(f"[묶음] {archive} ({archive.stat().st_size:,} bytes)")
    from google.colab import files

    files.download(str(archive))
    return archive


print("GLIM79 AR58 단일 셀 시작")
from google.colab import drive

drive.mount(str(DRIVE), force_remount=False)
materialize_sources()
ensure_torch_251()

data_path = find_registered_asset("glim_j_train.jsonl", ASSETS["glim_j_train.jsonl"])
checkpoint_path = find_registered_asset(
    "glim_50_finite_role_replay_2g_ep1.pt",
    ASSETS["glim_50_finite_role_replay_2g_ep1.pt"],
)

python = sys.executable
selftest_rc = run_logged(
    "자기시험",
    [python, str(MAIN), "--mode", "self-test"],
    SELFTEST_LOG,
)
if selftest_rc != 0:
    package_and_download("SELFTEST_BLOCKED")
    raise RuntimeError("자기시험 실패: 공식 실행을 열지 않았어.")

preflight_rc = run_logged(
    "CUDA 사전점검",
    [
        python,
        str(MAIN),
        "--mode",
        "preflight",
        "--data",
        str(data_path),
        "--checkpoint",
        str(checkpoint_path),
        "--output",
        str(PREFLIGHT),
    ],
    PREFLIGHT_LOG,
)
receipt = json.loads(PREFLIGHT.read_text(encoding="utf-8")) if PREFLIGHT.exists() else {}
preflight_pass = (
    preflight_rc == 0
    and receipt.get("status") == "pass"
    and receipt.get("verdict") == "PASS_PREFLIGHT_AUTHORIZE_OFFICIAL_RUN"
    and receipt.get("score_opened") is False
)
print(f"[사전점검 판정] pass={preflight_pass}, verdict={receipt.get('verdict')}")
if not preflight_pass:
    package_and_download("PREFLIGHT_BLOCKED")
    raise RuntimeError("사전점검이 막혀 공식 직접판은 실행하지 않았어.")

if not RUN_OFFICIAL_AFTER_PREFLIGHT:
    package_and_download("PREFLIGHT_PASS")
    raise SystemExit("사전점검만 통과했어. RUN_OFFICIAL_AFTER_PREFLIGHT=True로 다시 실행하면 돼.")

run_rc = run_logged(
    "공식 1% 직접판",
    [
        python,
        str(MAIN),
        "--mode",
        "run",
        "--data",
        str(data_path),
        "--checkpoint",
        str(checkpoint_path),
        "--preflight-receipt",
        str(PREFLIGHT),
        "--output",
        str(RESULT),
    ],
    RUN_LOG,
)
final = json.loads(RESULT.read_text(encoding="utf-8")) if RESULT.exists() else {}
print("\n[최종 판정]", final.get("verdict"), "status=", final.get("status"))
package_and_download("COMPLETE" if run_rc == 0 else "RUN_BLOCKED")
if run_rc != 0:
    raise RuntimeError("공식 직접판이 오류/예산으로 중단됐어. 내려받은 ZIP을 보내줘.")
'''

wrapper = template.replace("__PAYLOADS_JSON__", repr(payloads)).replace(
    "__ASSETS_JSON__", repr(ASSETS)
)
OUTPUT.write_text(wrapper, encoding="utf-8", newline="\n")
print(OUTPUT)
print(f"sha256={sha256(OUTPUT.read_bytes())}")
print(f"bytes={OUTPUT.stat().st_size}")
