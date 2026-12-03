#!/usr/bin/env python3
"""Build the self-contained GLIM3 104F+104I Colab one-cell runner."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUNNER_PATH = ROOT / "GLIM3_104FI_COLAB_원셀복붙.py"
MANIFEST_PATH = ROOT / "GLIM3_104FI_COLAB_MANIFEST.json"
EMBEDDED_FILES = (
    "glim_encoder.py",
    "GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL.py",
    "GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL.py",
    "GLIM3_104E_BOUNDED_CONTEXT_KNN_LOCAL.py",
    "GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL.py",
    "GLIM3_104G_LOSSLESS_MULTIATOM_COMPRESSION_LOCAL.py",
    "GLIM3_104I_ONDEMAND_POINTER_COMPRESSION_LOCAL.py",
    "glim3_104e_bounded_context_knn_results.json",
    "glim3_104h_variable_multiatom_compression_results.json",
)
F_RESULT = ROOT / "glim3_104f_coverage_matched_permutation_results.json"
I_RESULT = ROOT / "glim3_104i_ondemand_pointer_compression_results.json"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def locked_reference() -> dict:
    f = json.loads(F_RESULT.read_text(encoding="utf-8"))
    i = json.loads(I_RESULT.read_text(encoding="utf-8"))
    return {
        "f": {
            "verdict": f["verdict"],
            "tail": f["branch"]["tail"],
            "neighbor_control_p95": f["controls"][
                "tail_neighbor_recall_p95_higher"
            ],
            "hybrid_control_p95": f["controls"][
                "tail_hybrid_recall_p95_higher"
            ],
            "gains": f["gains"],
            "covered_sources": f["matched_opportunity"]["ordered_index"][
                "covered_sources"
            ],
            "candidate_budget_checksum": f["matched_opportunity"][
                "branch_candidate_budget"
            ]["candidate_count_checksum"],
            "minimum_nonself": f["matched_opportunity"][
                "minimum_nonself_mapped_neighbor_fraction"
            ],
        },
        "i": {
            "verdict": i["verdict"],
            "scale_curve": [
                {
                    "train_chars": row["train_chars"],
                    "covered_sources": row["covered_sources"],
                    "pointer_references": row["pointer_references"],
                    "materialized_output_entries": row[
                        "materialized_output_entries"
                    ],
                    "transfer_layer_compression_ratio": row[
                        "transfer_layer_compression_ratio"
                    ],
                    "total_system_compression_ratio": row[
                        "total_system_compression_ratio"
                    ],
                    "materialized_outputs_identical": row[
                        "materialized_outputs_identical"
                    ],
                }
                for row in i["scale_curve"]
            ],
            "scale_gains": i["scale_gains"],
            "transfer_max_difference": i["transfer_preservation"][
                "maximum_absolute_difference"
            ],
            "tail": i["transfer_preservation"]["decoded_pointer_branch"][
                "tail"
            ],
        },
    }


def build_zip() -> tuple[bytes, dict[str, str]]:
    hashes: dict[str, str] = {}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in EMBEDDED_FILES:
            payload = (ROOT / name).read_bytes()
            hashes[name] = sha256_bytes(payload)
            info = zipfile.ZipInfo(name)
            info.date_time = (2026, 7, 21, 0, 0, 0)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, payload)
    return buffer.getvalue(), hashes


def runner_source(
    bundle: bytes,
    file_hashes: dict[str, str],
    reference: dict,
    corpus_sha256: str,
) -> str:
    payload_b85 = base64.b85encode(bundle).decode("ascii")
    header = textwrap.dedent(
        '''\
        # GLIM3 104F + 104I Colab one-cell locked confirmation
        # 이 파일 전체를 Colab 코드 셀 하나에 복붙해서 실행하면 된다.
        # 기본 코퍼스 위치: /content/drive/MyDrive/korean_corpus.txt
        # GPU는 필요 없다. CPU 런타임으로 약 4~8분 예상.
        #
        # Experiment card
        # Question: local 104F strongest-control PASS와 104I lossless scaling
        # compression PASS가 독립 Colab 런타임에서 동일하게 재현되는가?
        # Invariant: exact corpus hash, source code, seeds, 20k vocabulary,
        # splits, 32 permutation controls, all registered gates and metrics.
        # Branch: Colab Python/NumPy runtime.
        # Control: 104F coverage-matched permutations and 104I materialized rows.
        # Gate: F와 I 모든 gate PASS + 잠근 핵심 지표 일치.
        # Claim boundary: PASS여도 BPC, 생성 품질, 인간 의미 이해 증명은 아니다.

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

        import numpy as np


        for _stream in (sys.stdout, sys.stderr):
            if hasattr(_stream, "reconfigure"):
                _stream.reconfigure(encoding="utf-8", errors="replace")


        CORPUS_NAME = "korean_corpus.txt"
        F_CODE = "GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL.py"
        I_CODE = "GLIM3_104I_ONDEMAND_POINTER_COMPRESSION_LOCAL.py"
        F_RESULT_NAME = "glim3_104f_coverage_matched_permutation_results.json"
        I_RESULT_NAME = "glim3_104i_ondemand_pointer_compression_results.json"
        OUTPUT_FOLDER = "GLIM3_104FI"
        SELFTEST_ONLY = os.environ.get("GLIM104FI_BUNDLE_SELFTEST") == "1"
        '''
    )
    constants = (
        "\nEXPECTED_CORPUS_SHA256 = " + repr(corpus_sha256) + "\n"
        + "EXPECTED_FILE_SHA256 = "
        + repr(file_hashes)
        + "\nLOCKED_REFERENCE = "
        + repr(reference)
        + "\nBUNDLE_SHA256 = "
        + repr(sha256_bytes(bundle))
        + "\nPAYLOAD_B85 = (\n"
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
            actual_bundle_hash = hashlib.sha256(bundle).hexdigest()
            if actual_bundle_hash != BUNDLE_SHA256:
                raise RuntimeError("embedded bundle SHA-256 mismatch")
            bundle_path = workdir / "embedded_104fi_bundle.zip"
            bundle_path.write_bytes(bundle)
            with zipfile.ZipFile(bundle_path) as archive:
                for member in archive.infolist():
                    destination = (workdir / member.filename).resolve()
                    if workdir != destination and workdir not in destination.parents:
                        raise RuntimeError(f"bundle path traversal 차단: {member.filename}")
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


        def run_streaming(command: list[str], workdir: Path, log_path: Path) -> None:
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
            if return_code != 0:
                raise RuntimeError(
                    f"실행 실패(return code={return_code}). 로그: {log_path}"
                )


        def assert_close(name: str, actual: float, expected: float, tolerance: float = 1e-12) -> None:
            if abs(float(actual) - float(expected)) > tolerance:
                raise AssertionError(
                    f"locked metric mismatch: {name}: actual={actual} expected={expected}"
                )


        def verify_f(result: dict) -> None:
            expected = LOCKED_REFERENCE["f"]
            if result["verdict"] != expected["verdict"] or not result["gates"]["passed"]:
                raise AssertionError("104F registered verdict/gates mismatch")
            for key, value in expected["tail"].items():
                if isinstance(value, float):
                    assert_close(f"F.tail.{key}", result["branch"]["tail"][key], value)
                elif result["branch"]["tail"][key] != value:
                    raise AssertionError(f"F.tail.{key} mismatch")
            assert_close(
                "F.neighbor_control_p95",
                result["controls"]["tail_neighbor_recall_p95_higher"],
                expected["neighbor_control_p95"],
            )
            assert_close(
                "F.hybrid_control_p95",
                result["controls"]["tail_hybrid_recall_p95_higher"],
                expected["hybrid_control_p95"],
            )
            for key, value in expected["gains"].items():
                assert_close(f"F.gains.{key}", result["gains"][key], value)
            opportunity = result["matched_opportunity"]
            if opportunity["ordered_index"]["covered_sources"] != expected["covered_sources"]:
                raise AssertionError("F covered_sources mismatch")
            if opportunity["branch_candidate_budget"]["candidate_count_checksum"] != expected["candidate_budget_checksum"]:
                raise AssertionError("F candidate budget checksum mismatch")
            assert_close(
                "F.minimum_nonself",
                opportunity["minimum_nonself_mapped_neighbor_fraction"],
                expected["minimum_nonself"],
            )


        def verify_i(result: dict) -> None:
            expected = LOCKED_REFERENCE["i"]
            if result["verdict"] != expected["verdict"] or not result["gates"]["passed"]:
                raise AssertionError("104I registered verdict/gates mismatch")
            if len(result["scale_curve"]) != len(expected["scale_curve"]):
                raise AssertionError("I scale curve length mismatch")
            for index, (actual, locked) in enumerate(zip(result["scale_curve"], expected["scale_curve"])):
                for key, value in locked.items():
                    if isinstance(value, float):
                        assert_close(f"I.scale[{index}].{key}", actual[key], value)
                    elif actual[key] != value:
                        raise AssertionError(f"I.scale[{index}].{key} mismatch")
            for key, value in expected["scale_gains"].items():
                if isinstance(value, float):
                    assert_close(f"I.scale_gains.{key}", result["scale_gains"][key], value)
                elif result["scale_gains"][key] != value:
                    raise AssertionError(f"I.scale_gains.{key} mismatch")
            assert_close(
                "I.transfer_max_difference",
                result["transfer_preservation"]["maximum_absolute_difference"],
                expected["transfer_max_difference"],
            )
            for key, value in expected["tail"].items():
                if isinstance(value, float):
                    assert_close(
                        f"I.tail.{key}",
                        result["transfer_preservation"]["decoded_pointer_branch"]["tail"][key],
                        value,
                    )
                elif result["transfer_preservation"]["decoded_pointer_branch"]["tail"][key] != value:
                    raise AssertionError(f"I.tail.{key} mismatch")


        print("[1/8] Embedded locked bundle extraction")
        if SELFTEST_ONLY:
            workdir = Path(tempfile.mkdtemp(prefix="GLIM3_104FI_BUNDLE_TEST_")).resolve()
            extract_locked_bundle(workdir)
            compile_locked_sources(workdir)
            print("✅ BUNDLE SELF-TEST PASS")
            raise SystemExit(0)

        try:
            from google.colab import drive, files
        except Exception as error:
            raise RuntimeError("이 셀은 Google Colab에서 실행해야 해.") from error

        drive.mount("/content/drive", force_remount=False)
        run_stamp = time.strftime("%Y%m%d_%H%M%S")
        workdir = Path(f"/content/GLIM3_104FI_RUN_{run_stamp}").resolve()
        workdir.mkdir(parents=True, exist_ok=False)
        extract_locked_bundle(workdir)


        print("[2/8] Exact corpus discovery and hash lock")
        search_paths = (
            Path("/content/drive/MyDrive/GLIM3_104FI") / CORPUS_NAME,
            Path("/content/drive/MyDrive") / CORPUS_NAME,
            Path("/content") / CORPUS_NAME,
        )
        corpus_path = next((path for path in search_paths if path.is_file()), None)
        if corpus_path is None:
            print(f"[UPLOAD] {CORPUS_NAME}을 선택해줘.")
            os.chdir("/content")
            uploaded = files.upload()
            candidate = Path("/content") / CORPUS_NAME
            if CORPUS_NAME not in uploaded or not candidate.is_file():
                raise FileNotFoundError(f"정확한 파일명 필요: {CORPUS_NAME}")
            corpus_path = candidate
            del uploaded
        corpus_path = corpus_path.resolve()
        print(f"[CORPUS] {corpus_path} ({corpus_path.stat().st_size:,} bytes)")
        verify_hash(corpus_path, EXPECTED_CORPUS_SHA256)


        print("[3/8] Runtime and static compile")
        compile_locked_sources(workdir)
        environment = {
            "timestamp": run_stamp,
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "bundle_sha256": BUNDLE_SHA256,
            "source_sha256": EXPECTED_FILE_SHA256,
        }

        output_dir = Path("/content/drive/MyDrive") / OUTPUT_FOLDER
        output_dir.mkdir(parents=True, exist_ok=True)
        environment_path = output_dir / "glim3_104fi_colab_environment.json"
        environment_path.write_text(
            json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
        )


        print("[4/8] Locked 104F strongest-control execution")
        f_result_path = workdir / F_RESULT_NAME
        f_log_path = output_dir / "glim3_104f_colab_stdout.txt"
        run_streaming(
            [
                sys.executable,
                str(workdir / F_CODE),
                "--corpus",
                str(corpus_path),
                "--results",
                str(f_result_path),
            ],
            workdir,
            f_log_path,
        )
        f_result = json.loads(f_result_path.read_text(encoding="utf-8"))


        print("[5/8] Locked 104F metric confirmation")
        verify_f(f_result)
        f_drive_path = output_dir / "glim3_104f_colab_confirmation_results.json"
        shutil.copy2(f_result_path, f_drive_path)
        print("✅ 104F LOCKED CONFIRMATION PASS")


        print("[6/8] Locked 104I scaling-compression execution")
        i_result_path = workdir / I_RESULT_NAME
        i_log_path = output_dir / "glim3_104i_colab_stdout.txt"
        run_streaming(
            [
                sys.executable,
                str(workdir / I_CODE),
                "--corpus",
                str(corpus_path),
                "--results",
                str(i_result_path),
            ],
            workdir,
            i_log_path,
        )
        i_result = json.loads(i_result_path.read_text(encoding="utf-8"))


        print("[7/8] Locked 104I metric confirmation")
        verify_i(i_result)
        i_drive_path = output_dir / "glim3_104i_colab_confirmation_results.json"
        shutil.copy2(i_result_path, i_drive_path)
        print("✅ 104I LOCKED CONFIRMATION PASS")


        print("[8/8] Final registered verdict")
        final_scale = i_result["scale_curve"][-1]
        summary = {
            "verdict": "GLIM3_104FI_COLAB_CONFIRMATION_PASS",
            "f_verdict": f_result["verdict"],
            "f_tail_exact": f_result["branch"]["tail"]["exact_top16_recall"],
            "f_tail_hybrid": f_result["branch"]["tail"]["exact_plus_borrowed_fixed32_recall"],
            "f_hybrid_minus_control_p95": f_result["gains"]["tail_ordered_hybrid_minus_control_p95"],
            "i_verdict": i_result["verdict"],
            "i_final_layer_ratio": final_scale["transfer_layer_compression_ratio"],
            "i_final_system_ratio": final_scale["total_system_compression_ratio"],
            "i_transfer_max_difference": i_result["transfer_preservation"]["maximum_absolute_difference"],
            "f_result": str(f_drive_path),
            "i_result": str(i_drive_path),
            "f_stdout": str(f_log_path),
            "i_stdout": str(i_log_path),
            "environment": str(environment_path),
        }
        summary_path = output_dir / "glim3_104fi_colab_confirmation_summary.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("\\n✅ GLIM3 104F+104I COLAB CONFIRMATION PASS")
        '''
    )
    return header + constants + payload_lines + "\n" + body


def main() -> None:
    required = [ROOT / name for name in EMBEDDED_FILES] + [F_RESULT, I_RESULT]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    bundle, hashes = build_zip()
    reference = locked_reference()
    f_source = json.loads(F_RESULT.read_text(encoding="utf-8"))
    corpus_sha256 = f_source["source"]["corpus_sha256"]
    source = runner_source(bundle, hashes, reference, corpus_sha256)
    RUNNER_PATH.write_text(source, encoding="utf-8", newline="\n")
    manifest = {
        "runner": RUNNER_PATH.name,
        "runner_sha256": sha256_bytes(RUNNER_PATH.read_bytes()),
        "embedded_bundle_sha256": sha256_bytes(bundle),
        "embedded_bundle_bytes": len(bundle),
        "runner_bytes": RUNNER_PATH.stat().st_size,
        "corpus_name": "korean_corpus.txt",
        "corpus_sha256": corpus_sha256,
        "embedded_files": hashes,
        "locked_reference": reference,
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
