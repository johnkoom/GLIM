# GLIM3 103N Colab one-cell confirmation runner
# 이 파일 전체를 Colab 코드 셀 하나에 복붙해서 실행한다.
# 먼저 MyDrive 루트 또는 MyDrive/GLIM3_103N 폴더에 아래 두 파일을 둔다.
#   1) GLIM3_103N_COLAB_CODE_BUNDLE.zip
#   2) glim3_101_100m_ep1_final.pt
#
# Experiment card
# Question: locked 103M -> sealed 103N 결과가 Colab GPU에서도 재현되는가?
# Invariant: checkpoint, selector, manifest, N code, gates, seed를 모두 고정한다.
# Branch: local CPU/runtime 대신 Colab GPU/AMP에서 독립 실행한다.
# Control: N 내부 matched shuffled selector와 forced-role controls를 그대로 유지한다.
# Gate: N 코드에 등록된 모든 gate가 통과해야 한다.
# Claim boundary: PASS여도 구조화 S/O replay 확인이지 자유 의미 생성 증명은 아니다.

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path


BUNDLE_NAME = "GLIM3_103N_COLAB_CODE_BUNDLE.zip"
CHECKPOINT_NAME = "glim3_101_100m_ep1_final.pt"
SELECTOR_NAME = "glim3_103j_query_family_selector.pt"
MANIFEST_NAME = "glim3_103m_structural_gate_manifest.pt"
TEST_CODE_NAME = "GLIM3_103N_SEALED_STRUCTURAL_REPLAY_LOCAL.py"

EXPECTED_SHA256 = {
    BUNDLE_NAME: "2eef3eba0f611edd138ec8db84509f6335716891add164e6ba01381bf9f60692",
    CHECKPOINT_NAME: "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30",
    SELECTOR_NAME: "fc0705ac5debb9480c50bb2157821b9ce633811ae5b31dc5addd2fd67a8805ad",
    MANIFEST_NAME: "c1fb9e842110ff2264926311b8905b572040991ab3e6a7e4482149ab1c9bda89",
    TEST_CODE_NAME: "1ed421fb367488b84203a71ba851be34350e9be46d17ff285652f237fc58937e",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify_hash(path: Path) -> None:
    expected = EXPECTED_SHA256[path.name]
    actual = sha256_file(path)
    print(f"[HASH] {path.name}: {actual}")
    if actual != expected:
        raise RuntimeError(
            f"해시 불일치: {path.name}\nexpected={expected}\nactual={actual}"
        )


print("[1/7] Google Drive mount")
try:
    from google.colab import drive, files

    drive.mount("/content/drive", force_remount=False)
except Exception as error:
    raise RuntimeError("이 셀은 Google Colab에서 실행해야 해.") from error


SEARCH_DIRS = (
    Path("/content/drive/MyDrive/GLIM3_103N"),
    Path("/content/drive/MyDrive"),
    Path("/content"),
)


def locate_or_upload(name: str) -> Path:
    for directory in SEARCH_DIRS:
        candidate = directory / name
        if candidate.is_file():
            print(f"[FOUND] {candidate}")
            return candidate.resolve()
    print(f"[UPLOAD] {name}을 선택해줘.")
    os.chdir("/content")
    uploaded = files.upload()
    candidate = Path("/content") / name
    if name not in uploaded or not candidate.is_file():
        raise FileNotFoundError(f"정확한 파일명으로 업로드해야 해: {name}")
    del uploaded
    return candidate.resolve()


print("[2/7] Locked input discovery")
bundle_path = locate_or_upload(BUNDLE_NAME)
checkpoint_path = locate_or_upload(CHECKPOINT_NAME)
verify_hash(bundle_path)
verify_hash(checkpoint_path)


print("[3/7] Fresh extraction")
run_stamp = time.strftime("%Y%m%d_%H%M%S")
workdir = Path(f"/content/GLIM3_103N_RUN_{run_stamp}").resolve()
workdir.mkdir(parents=True, exist_ok=False)
with zipfile.ZipFile(bundle_path) as archive:
    for member in archive.infolist():
        destination = (workdir / member.filename).resolve()
        if workdir != destination and workdir not in destination.parents:
            raise RuntimeError(f"bundle path traversal 차단: {member.filename}")
    archive.extractall(workdir)
print(f"[WORKDIR] {workdir}")

selector_path = workdir / SELECTOR_NAME
manifest_path = workdir / MANIFEST_NAME
test_code_path = workdir / TEST_CODE_NAME
for locked_path in (selector_path, manifest_path, test_code_path):
    if not locked_path.is_file():
        raise FileNotFoundError(locked_path)
    verify_hash(locked_path)


print("[4/7] GPU/runtime audit")
import torch

if not torch.cuda.is_available():
    raise RuntimeError("Colab 런타임 유형을 GPU로 바꾸고 다시 실행해줘.")
gpu_name = torch.cuda.get_device_name(0)
print(f"[GPU] {gpu_name}")
print(f"[PYTORCH] {torch.__version__} | CUDA {torch.version.cuda}")

output_dir = Path("/content/drive/MyDrive/GLIM3_103N")
output_dir.mkdir(parents=True, exist_ok=True)
result_path = output_dir / "glim3_103n_colab_confirmation_results.json"
log_path = output_dir / "glim3_103n_colab_confirmation_stdout.txt"
environment_path = output_dir / "glim3_103n_colab_environment.json"

environment = {
    "timestamp": run_stamp,
    "python": sys.version,
    "platform": platform.platform(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu": gpu_name,
    "bundle_sha256": sha256_file(bundle_path),
    "checkpoint_sha256": sha256_file(checkpoint_path),
    "selector_sha256": sha256_file(selector_path),
    "manifest_sha256": sha256_file(manifest_path),
    "test_code_sha256": sha256_file(test_code_path),
}
environment_path.write_text(
    json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
)


print("[5/7] Static compile")
compile_command = [
    sys.executable,
    "-m",
    "py_compile",
    str(test_code_path),
]
subprocess.run(compile_command, cwd=workdir, check=True)


print("[6/7] Locked 103N execution — 결과가 나올 때까지 기다리면 돼")
command = [
    sys.executable,
    str(test_code_path),
    "--checkpoint",
    str(checkpoint_path),
    "--selector",
    str(selector_path),
    "--manifest",
    str(manifest_path),
    "--results",
    str(result_path),
]
log_lines: list[str] = []
process = subprocess.Popen(
    command,
    cwd=workdir,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    encoding="utf-8",
    errors="replace",
    bufsize=1,
)
assert process.stdout is not None
for line in process.stdout:
    print(line, end="")
    log_lines.append(line)
return_code = process.wait()
log_path.write_text("".join(log_lines), encoding="utf-8")
if return_code != 0:
    raise RuntimeError(
        f"103N 실행 실패(return code={return_code}). 로그: {log_path}"
    )
if not result_path.is_file():
    raise FileNotFoundError(result_path)


print("[7/7] Registered verdict")
result = json.loads(result_path.read_text(encoding="utf-8"))
aligned = result["aligned"]
control = result["shuffled_control"]
gates = result["gates"]
summary = {
    "verdict": result["verdict"],
    "exact_replay": aligned["exact_recall"],
    "pair_flip": aligned["pair_flip_accuracy"],
    "shuffled_control": control["exact_recall"],
    "strongest_control_gap": result["aligned_minus_strongest_control"],
    "inactive_bpc_delta": result["inactive_language_identity"][
        "derived_natural_bpc_delta"
    ],
    "active_repeat4_delta": result["active_generation_safety"]["repeat4_delta"],
    "unknown_query_characters": result["unknown_query_characters"],
    "all_gates_passed": gates["passed"],
    "result_file": str(result_path),
    "stdout_file": str(log_path),
    "environment_file": str(environment_path),
}
print(json.dumps(summary, ensure_ascii=False, indent=2))

if not gates["passed"]:
    failed = [name for name, passed in gates.items() if name != "passed" and not passed]
    raise AssertionError(f"COLAB CONFIRMATION FAIL: {failed}")

print("\n✅ COLAB CONFIRMATION PASS — locked 103N 전 게이트 재현 완료")
