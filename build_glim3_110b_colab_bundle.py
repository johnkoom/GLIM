#!/usr/bin/env python3
"""Build the self-contained GLIM3 110B Colab one-cell confirmation runner."""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ENTRY_NAME = "GLIM3_110B_LOCKED_ARTIFACT_COLAB_CONFIRMATION.py"
CARD_NAME = "GLIM3_110B_실험카드.md"
ADAPTER_NAME = "glim3_110a_candidate.pt"
REFERENCE_NAME = "glim3_110a_exact_frame_decoder_rescue_results.json"
CHECKPOINT_NAME = "glim3_101_100m_ep1_final.pt"
CORPUS_NAME = "korean_corpus.txt"
RUNNER_PATH = ROOT / "GLIM3_110B_COLAB_원셀복붙.py"
MANIFEST_PATH = ROOT / "GLIM3_110B_COLAB_MANIFEST.json"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def local_dependency_tree(entry: str) -> list[str]:
    queue = [entry]
    seen: set[str] = set()
    while queue:
        name = queue.pop(0)
        if name in seen:
            continue
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(path)
        seen.add(name)
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=name)
        modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module.split(".")[0])
        for module in modules:
            candidate = f"{module}.py"
            if (ROOT / candidate).is_file() and candidate not in seen:
                queue.append(candidate)
    return sorted(seen)


def embedded_files() -> list[str]:
    return local_dependency_tree(ENTRY_NAME) + [
        CARD_NAME,
        ADAPTER_NAME,
        REFERENCE_NAME,
    ]


def build_zip(names: list[str]) -> tuple[bytes, dict[str, str]]:
    hashes: dict[str, str] = {}
    buffer = io.BytesIO()
    with zipfile.ZipFile(
        buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for name in names:
            payload = (ROOT / name).read_bytes()
            hashes[name] = sha256_bytes(payload)
            info = zipfile.ZipInfo(name)
            info.date_time = (2026, 7, 22, 0, 0, 0)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, payload)
    return buffer.getvalue(), hashes


def runner_source(
    bundle: bytes,
    file_hashes: dict[str, str],
    checkpoint_sha256: str,
    corpus_sha256: str,
) -> str:
    payload_b85 = base64.b85encode(bundle).decode("ascii")
    header = textwrap.dedent(
        '''\
        # GLIM3 110B Colab one-cell locked artifact confirmation
        # 이 파일 전체를 Colab GPU 코드 셀 하나에 복붙해서 실행하면 된다.
        # MyDrive 루트 또는 MyDrive/GLIM3_110B에 아래 두 파일만 있으면 된다.
        #   1) glim3_101_100m_ep1_final.pt
        #   2) korean_corpus.txt
        # 시간 제한은 없고, arm별 partial은 MyDrive/GLIM3_110B에 저장된다.
        # 예상: GPU 약 14~20분. 런타임/GPU에 따라 더 걸릴 수 있다.
        #
        # Question: locked 110A candidate+decoder가 다른 GPU에서도 matched
        # BPC, semantic, generation safety gates를 함께 통과하는가?
        # Claim boundary: training reproduction, free-text meaning causality,
        # human quality and packed execution are not proved by this run.

        from __future__ import annotations

        import base64
        import hashlib
        import json
        import os
        import platform
        import shutil
        import subprocess
        import sys
        import tempfile
        import time
        import zipfile
        from pathlib import Path


        for _stream in (sys.stdout, sys.stderr):
            if hasattr(_stream, "reconfigure"):
                _stream.reconfigure(encoding="utf-8", errors="replace")


        CHECKPOINT_NAME = "glim3_101_100m_ep1_final.pt"
        CORPUS_NAME = "korean_corpus.txt"
        ENTRY_NAME = "GLIM3_110B_LOCKED_ARTIFACT_COLAB_CONFIRMATION.py"
        ADAPTER_NAME = "glim3_110a_candidate.pt"
        REFERENCE_NAME = "glim3_110a_exact_frame_decoder_rescue_results.json"
        OUTPUT_FOLDER = "GLIM3_110B"
        SELFTEST_ONLY = os.environ.get("GLIM110B_BUNDLE_SELFTEST") == "1"
        '''
    )
    constants = (
        "\nEXPECTED_CHECKPOINT_SHA256 = " + repr(checkpoint_sha256) + "\n"
        + "EXPECTED_CORPUS_SHA256 = " + repr(corpus_sha256) + "\n"
        + "EXPECTED_FILE_SHA256 = " + repr(file_hashes) + "\n"
        + "BUNDLE_SHA256 = " + repr(sha256_bytes(bundle)) + "\n"
        + "PAYLOAD_B85 = (\n"
    )
    payload_lines = "\n".join(
        f"    {payload_b85[index:index + 100]!r}"
        for index in range(0, len(payload_b85), 100)
    )
    body = textwrap.dedent(
        '''
        )


        def sha256_file(path: Path) -> str:
            digest = hashlib.sha256()
            with path.open("rb") as source:
                while block := source.read(8 * 1024 * 1024):
                    digest.update(block)
            return digest.hexdigest()


        def verify_hash(path: Path, expected: str) -> None:
            actual = sha256_file(path)
            print(f"[HASH] {path.name}: {actual}")
            if actual != expected:
                raise RuntimeError(
                    f"해시 불일치: {path.name}\\nexpected={expected}\\nactual={actual}"
                )


        def extract_locked_bundle(workdir: Path) -> None:
            bundle = base64.b85decode("".join(PAYLOAD_B85).encode("ascii"))
            if hashlib.sha256(bundle).hexdigest() != BUNDLE_SHA256:
                raise RuntimeError("embedded 110B bundle SHA-256 mismatch")
            bundle_path = workdir / "embedded_110b_bundle.zip"
            bundle_path.write_bytes(bundle)
            with zipfile.ZipFile(bundle_path) as archive:
                for member in archive.infolist():
                    destination = (workdir / member.filename).resolve()
                    if workdir != destination and workdir not in destination.parents:
                        raise RuntimeError(
                            f"bundle path traversal 차단: {member.filename}"
                        )
                archive.extractall(workdir)
            bundle_path.unlink()
            for name, expected in EXPECTED_FILE_SHA256.items():
                path = workdir / name
                if not path.is_file():
                    raise FileNotFoundError(path)
                verify_hash(path, expected)


        def compile_locked_sources(workdir: Path) -> None:
            sources = [
                str(workdir / name)
                for name in EXPECTED_FILE_SHA256
                if name.endswith(".py")
            ]
            subprocess.run(
                [sys.executable, "-m", "py_compile", *sources],
                cwd=workdir,
                check=True,
            )


        def locate_or_upload(name: str, files_module) -> Path:
            search_dirs = (
                Path("/content/drive/MyDrive/GLIM3_110B"),
                Path("/content/drive/MyDrive"),
                Path("/content"),
            )
            for directory in search_dirs:
                candidate = directory / name
                if candidate.is_file():
                    print(f"[FOUND] {candidate}")
                    return candidate.resolve()
            print(f"[UPLOAD] {name}을 선택해줘.")
            os.chdir("/content")
            uploaded = files_module.upload()
            candidate = Path("/content") / name
            if name not in uploaded or not candidate.is_file():
                raise FileNotFoundError(f"정확한 파일명 필요: {name}")
            del uploaded
            return candidate.resolve()


        def run_streaming(command: list[str], workdir: Path, log_path: Path) -> int:
            lines: list[str] = []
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
                lines.append(line)
            return_code = process.wait()
            log_path.write_text("".join(lines), encoding="utf-8")
            return return_code


        print("[1/8] Embedded locked bundle extraction")
        if SELFTEST_ONLY:
            workdir = Path(tempfile.mkdtemp(prefix="GLIM3_110B_BUNDLE_TEST_")).resolve()
            extract_locked_bundle(workdir)
            compile_locked_sources(workdir)
            subprocess.run(
                [
                    sys.executable,
                    str(workdir / ENTRY_NAME),
                    "--adapter",
                    str(workdir / ADAPTER_NAME),
                    "--reference",
                    str(workdir / REFERENCE_NAME),
                    "--self-test",
                ],
                cwd=workdir,
                check=True,
            )
            print("✅ GLIM3 110B BUNDLE SELF-TEST PASS")
            raise SystemExit(0)

        try:
            from google.colab import drive, files
        except Exception as error:
            raise RuntimeError("이 셀은 Google Colab에서 실행해야 해.") from error

        drive.mount("/content/drive", force_remount=False)
        run_stamp = time.strftime("%Y%m%d_%H%M%S")
        workdir = Path(f"/content/GLIM3_110B_RUN_{run_stamp}").resolve()
        workdir.mkdir(parents=True, exist_ok=False)
        extract_locked_bundle(workdir)


        print("[2/8] Locked checkpoint and corpus discovery")
        checkpoint_path = locate_or_upload(CHECKPOINT_NAME, files)
        corpus_path = locate_or_upload(CORPUS_NAME, files)
        verify_hash(checkpoint_path, EXPECTED_CHECKPOINT_SHA256)
        verify_hash(corpus_path, EXPECTED_CORPUS_SHA256)


        print("[3/8] GPU/runtime audit")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Colab 런타임 유형을 GPU로 바꾸고 다시 실행해줘.")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[GPU] {gpu_name}")
        print(f"[PYTORCH] {torch.__version__} | CUDA {torch.version.cuda}")
        compile_locked_sources(workdir)


        print("[4/8] Output and resumable partial setup")
        output_dir = Path("/content/drive/MyDrive") / OUTPUT_FOLDER
        output_dir.mkdir(parents=True, exist_ok=True)
        result_path = output_dir / "glim3_110b_colab_confirmation_results.json"
        partial_path = output_dir / "glim3_110b_colab_partial.pt"
        log_path = output_dir / "glim3_110b_colab_stdout.txt"
        environment_path = output_dir / "glim3_110b_colab_environment.json"
        summary_path = output_dir / "glim3_110b_colab_confirmation_summary.json"
        environment = {
            "timestamp": run_stamp,
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": gpu_name,
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "corpus_sha256": sha256_file(corpus_path),
            "bundle_sha256": BUNDLE_SHA256,
            "source_sha256": EXPECTED_FILE_SHA256,
        }
        environment_path.write_text(
            json.dumps(environment, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


        print("[5/8] Locked artifact self-test")
        subprocess.run(
            [
                sys.executable,
                str(workdir / ENTRY_NAME),
                "--adapter",
                str(workdir / ADAPTER_NAME),
                "--reference",
                str(workdir / REFERENCE_NAME),
                "--self-test",
            ],
            cwd=workdir,
            check=True,
        )


        print("[6/8] Locked 110B execution — 시간 제한 없이 끝까지 실행")
        command = [
            sys.executable,
            str(workdir / ENTRY_NAME),
            "--checkpoint",
            str(checkpoint_path),
            "--corpus",
            str(corpus_path),
            "--adapter",
            str(workdir / ADAPTER_NAME),
            "--reference",
            str(workdir / REFERENCE_NAME),
            "--results",
            str(result_path),
            "--partial",
            str(partial_path),
        ]
        return_code = run_streaming(command, workdir, log_path)
        if return_code != 0:
            raise RuntimeError(
                f"110B 실행 오류(return code={return_code}). 로그: {log_path}"
            )
        if not result_path.is_file():
            raise FileNotFoundError(result_path)


        print("[7/8] Registered verdict collection")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        comparison = result["generation"]["guarded_candidate_vs_base"]
        summary = {
            "verdict": result["verdict"],
            "all_gates_passed": result["gates"]["passed"],
            "bpc_delta": result["evaluation"]["validation"]["bpc_delta"],
            "semantic_margin_delta": result["evaluation"]["semantic"]["margin_delta"],
            "repeat4_delta": comparison["repeat4_delta"],
            "cycle_delta": comparison["cycle_delta"],
            "unique_delta": comparison["unique_delta"],
            "candidate_intervention_rate": result["generation"]["guarded_candidate"]["decoder"]["intervention_rate"],
            "candidate_fallbacks": result["generation"]["guarded_candidate"]["decoder"]["fallbacks"],
            "result_file": str(result_path),
            "stdout_file": str(log_path),
            "environment_file": str(environment_path),
            "partial_file": str(partial_path),
        }
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))


        print("[8/8] Final confirmation")
        if result["gates"]["passed"]:
            print("\\n✅ GLIM3 110B COLAB CONFIRMATION PASS")
        else:
            failed = [
                name
                for name, passed in result["gates"].items()
                if name != "passed" and not passed
            ]
            print(f"\\n❌ GLIM3 110B COLAB SCIENTIFIC FAIL: {failed}")
            print("결과 JSON은 정상 저장됐고, 이건 코드 오류가 아니라 등록 게이트 실패야.")
        '''
    )
    return header + constants + payload_lines + "\n" + body


def main() -> None:
    names = embedded_files()
    missing = [name for name in names if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(missing)
    reference = json.loads((ROOT / REFERENCE_NAME).read_text(encoding="utf-8"))
    checkpoint_sha256 = reference["source"]["checkpoint_sha256"]
    corpus_sha256 = reference["source"]["corpus_sha256"]
    bundle, hashes = build_zip(names)
    source = runner_source(bundle, hashes, checkpoint_sha256, corpus_sha256)
    RUNNER_PATH.write_text(source, encoding="utf-8", newline="\n")
    manifest = {
        "runner": RUNNER_PATH.name,
        "runner_sha256": sha256_file(RUNNER_PATH),
        "embedded_bundle_sha256": sha256_bytes(bundle),
        "embedded_bundle_bytes": len(bundle),
        "runner_bytes": RUNNER_PATH.stat().st_size,
        "checkpoint_name": CHECKPOINT_NAME,
        "checkpoint_sha256": checkpoint_sha256,
        "corpus_name": CORPUS_NAME,
        "corpus_sha256": corpus_sha256,
        "embedded_files": hashes,
        "experiment": {
            "top_k": 32,
            "ngram": 4,
            "memory_entries": 255,
            "prompts": 64,
            "tokens": 128,
            "timeout": None,
        },
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
