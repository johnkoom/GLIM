from __future__ import annotations

import base64
import gzip
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_80_SELF_TRAJECTORY_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_80_SELF_TRAJECTORY_FRAME_TRAINING_DIRECT.py",
    "GLIM_80_SELF_TRAJECTORY_FRAME_TRAINING_DIRECT_CARD.md",
    "GLIM_79_AR58_FRAME_AUTOREGRESSIVE_DIRECT.py",
    "GLIM_61P_BACKBONE_TOURNAMENT.py",
    "glim_encoder.py",
)
ASSETS = {
    "glim_j_train.jsonl": "b24d2f1fcab24536774606f0f6b198aec647561e72f36cfbfdf7968d5b245737",
    "glim_50_finite_role_replay_2g_ep1.pt": "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


payloads = {}
for name in FILES:
    raw = (ROOT / name).read_bytes()
    payloads[name] = {
        "sha256": digest(raw),
        "gzip_b64": base64.b64encode(gzip.compress(raw, compresslevel=9)).decode(),
    }

template = r'''# GLIM80 자기궤적 글몸학습 - Colab 단일 셀
# 전체를 새 코드 셀 하나에 복붙하고 실행하면 된다.
from __future__ import annotations

import base64, gzip, hashlib, importlib.metadata, json, subprocess, sys, time, zipfile
from pathlib import Path

WORK = Path("/content/glim80_self_trajectory")
DRIVE = Path("/content/drive")
MAIN = WORK / "GLIM_80_SELF_TRAJECTORY_FRAME_TRAINING_DIRECT.py"
PREFLIGHT = WORK / "GLIM80_PREFLIGHT.json"
RESULT = WORK / "GLIM80_RESULTS.json"
PAYLOADS = __PAYLOADS__
ASSETS = __ASSETS__


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def materialize() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    for name, receipt in PAYLOADS.items():
        raw = gzip.decompress(base64.b64decode(receipt["gzip_b64"]))
        if hashlib.sha256(raw).hexdigest() != receipt["sha256"]:
            raise RuntimeError(f"내장 SHA 불일치: {name}")
        (WORK / name).write_bytes(raw)
        print(f"[내장복원] {name} {receipt['sha256'][:12]}...")


def ensure_torch() -> None:
    try:
        version = importlib.metadata.version("torch").split("+")[0]
    except importlib.metadata.PackageNotFoundError:
        version = "missing"
    if version == "2.5.1":
        print("[환경] torch 2.5.1 확인")
        return
    print(f"[환경] torch {version} -> 2.5.1+cu121 설치")
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q", "--upgrade",
        "--force-reinstall", "torch==2.5.1", "--index-url",
        "https://download.pytorch.org/whl/cu121"
    ], check=True)


def find_asset(name: str, expected: str) -> Path:
    common = [
        DRIVE / "MyDrive" / name,
        DRIVE / "MyDrive" / "GLIM" / name,
        DRIVE / "MyDrive" / "GLIM_J_COMP" / name,
        DRIVE / "MyDrive" / "GLIM50" / name,
        DRIVE / "MyDrive" / "글림파일들" / name,
    ]
    seen = set()
    for path in [p for p in common if p.is_file()] + list(DRIVE.rglob(name)):
        path = path.resolve()
        if path in seen:
            continue
        seen.add(path)
        print(f"[자산검사] {path}")
        if sha256_file(path) == expected:
            print(f"[자산확정] {name} {expected[:12]}...")
            return path
    raise FileNotFoundError(f"등록 SHA의 {name}을 Drive에서 못 찾았어")


def run(label: str, args: list[str], log: Path) -> int:
    print(f"\n[{label}] {' '.join(args)}", flush=True)
    started = time.time()
    with log.open("w", encoding="utf-8") as out:
        process = subprocess.Popen(args, cwd=WORK, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="backslashreplace", bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            out.write(line)
        code = process.wait()
    print(f"[{label}] exit={code}, {time.time()-started:.1f}s")
    return code


def download(tag: str) -> None:
    archive = WORK / f"GLIM80_{tag}.zip"
    names = [
        *PAYLOADS.keys(), "selftest.log", "preflight.log", "run.log",
        PREFLIGHT.name, RESULT.name,
    ]
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in names:
            path = WORK / name
            if path.exists():
                zf.write(path, arcname=path.name)
    print(f"[다운로드] {archive} {archive.stat().st_size:,} bytes")
    from google.colab import files
    files.download(str(archive))


print("GLIM80 자기궤적 직접판 시작")
from google.colab import drive
drive.mount(str(DRIVE), force_remount=False)
materialize()
ensure_torch()
data = find_asset("glim_j_train.jsonl", ASSETS["glim_j_train.jsonl"])
checkpoint = find_asset("glim_50_finite_role_replay_2g_ep1.pt", ASSETS["glim_50_finite_role_replay_2g_ep1.pt"])
py = sys.executable

if run("자기시험", [py, str(MAIN), "--mode", "self-test"], WORK/"selftest.log") != 0:
    download("SELFTEST_BLOCKED")
    raise RuntimeError("자기시험 실패")

pre_code = run("CUDA 사전점검", [py, str(MAIN), "--mode", "preflight",
    "--data", str(data), "--checkpoint", str(checkpoint),
    "--output", str(PREFLIGHT)], WORK/"preflight.log")
pre = json.loads(PREFLIGHT.read_text(encoding="utf-8")) if PREFLIGHT.exists() else {}
if not (pre_code == 0 and pre.get("status") == "pass" and pre.get("score_opened") is False):
    download("PREFLIGHT_BLOCKED")
    raise RuntimeError(f"사전점검 차단: {pre.get('verdict')}")

run_code = run("공식 1% 직접판", [py, str(MAIN), "--mode", "run",
    "--data", str(data), "--checkpoint", str(checkpoint),
    "--preflight-receipt", str(PREFLIGHT), "--output", str(RESULT)],
    WORK/"run.log")
final = json.loads(RESULT.read_text(encoding="utf-8")) if RESULT.exists() else {}
print(f"[최종] status={final.get('status')} verdict={final.get('verdict')}")
download("COMPLETE" if run_code == 0 else "RUN_BLOCKED")
if run_code != 0:
    raise RuntimeError("공식판 오류/예산 중단")
'''

wrapper = template.replace("__PAYLOADS__", repr(payloads)).replace(
    "__ASSETS__", repr(ASSETS)
)
OUTPUT.write_text(wrapper, encoding="utf-8", newline="\n")
print(OUTPUT)
print(f"sha256={digest(OUTPUT.read_bytes())}")
print(f"bytes={OUTPUT.stat().st_size}")
