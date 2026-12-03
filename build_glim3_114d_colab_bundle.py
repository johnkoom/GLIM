#!/usr/bin/env python3
"""Build the self-contained GLIM3 114D Colab one-cell confirmation runner."""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import textwrap
import zipfile


ROOT = Path(__file__).resolve().parent
ENTRY_NAME = "GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL.py"
CARD_114D = "GLIM3_114D_실험카드.md"
CARD_114C = "GLIM3_114C_실험카드.md"
REFERENCE_114D = "glim3_114d_raw4_semantic_event_replay_results.json"
REFERENCE_114C = "glim3_114c_raw4_gleom_relation_scale_results.json"
CORPUS_NAME = "korean_corpus.txt"
KORLEX_RELATION = (
    "external_eval/Korlex-Embedding-model/Korlex/KorLex_API/transR/"
    "new_korean_simlex_shp_transR.txt"
)
KORLEX_INVENTORY = (
    "external_eval/Korlex-Embedding-model/Korlex/KorLex_API/KorLex_api/"
    "all_kwn_korean_synsets_vocab.json"
)
RUNNER_PATH = ROOT / "GLIM3_114D_COLAB_원셀복붙.py"
MANIFEST_PATH = ROOT / "GLIM3_114D_COLAB_MANIFEST.json"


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
        tree = ast.parse(
            path.read_text(encoding="utf-8-sig"), filename=name
        )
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
        CARD_114D,
        CARD_114C,
        REFERENCE_114D,
        REFERENCE_114C,
        KORLEX_RELATION,
        KORLEX_INVENTORY,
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
            info.date_time = (2026, 7, 23, 0, 0, 0)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, payload)
    return buffer.getvalue(), hashes


def critical_payload(result: dict) -> dict:
    relation = result["relation"]
    return {
        "verdict": result["verdict"],
        "verification": result["verification"],
        "preflight": result["preflight"],
        "graph": result["graph"],
        "relation": {
            "queries": relation["queries"],
            "aligned_correct": relation["aligned_correct"],
            "aligned_accuracy": relation["aligned_accuracy"],
            "unique_top1_rate": relation["unique_top1_rate"],
            "ties_or_abstentions": relation["ties_or_abstentions"],
            "control_accuracies": relation["control_accuracies"],
            "control_p95_accuracy": relation["control_p95_accuracy"],
            "control_max_accuracy": relation["control_max_accuracy"],
            "strongest_control_index": relation["strongest_control_index"],
            "aligned_minus_control_p95": relation[
                "aligned_minus_control_p95"
            ],
            "aligned_minus_control_max": relation[
                "aligned_minus_control_max"
            ],
        },
        "replay": result["replay"],
        "integrity": result["integrity"],
        "efficiency": result["efficiency"],
        "score_samples": result["score_samples"],
        "pair_outcomes": result["pair_outcomes"],
        "gates": result["gates"],
    }


def canonical_sha256(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256_bytes(encoded)


def runner_source(
    bundle: bytes,
    file_hashes: dict[str, str],
    corpus_sha256: str,
    critical_sha256: str,
    bootstrap_reference: dict,
) -> str:
    payload_b85 = base64.b85encode(bundle).decode("ascii")
    header = textwrap.dedent(
        '''\
        # GLIM3 114D Colab one-cell locked confirmation
        # 이 파일 전체를 Colab 코드 셀 하나에 복붙해서 실행하면 된다.
        # GPU는 필요 없다. MyDrive 루트 또는 MyDrive/GLIM3_114D에
        # korean_corpus.txt 한 파일만 있으면 된다.
        # 예상 CPU 시간은 런타임에 따라 약 8~20분이며 시간 제한은 없다.
        #
        # Question: 봉인된 114D raw4 8-way 의미 사건 선택과 exact 58-bit
        # replay가 독립 Colab 런타임에서도 동일하게 재현되는가?
        # Claim boundary: 같은 corpus/label/code의 runtime 재현 확인이다.
        # 독립 label 재현, BPC, 자연 event scanner, 생성 개선은 증명하지 않는다.

        from __future__ import annotations

        import base64
        import hashlib
        import json
        import os
        import platform
        import subprocess
        import sys
        import tempfile
        import time
        import zipfile
        from pathlib import Path


        for _stream in (sys.stdout, sys.stderr):
            if hasattr(_stream, "reconfigure"):
                _stream.reconfigure(encoding="utf-8", errors="replace")


        CORPUS_NAME = "korean_corpus.txt"
        ENTRY_NAME = "GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL.py"
        REFERENCE_114D = "glim3_114d_raw4_semantic_event_replay_results.json"
        REFERENCE_114C = "glim3_114c_raw4_gleom_relation_scale_results.json"
        KORLEX_ROOT = "external_eval/Korlex-Embedding-model"
        OUTPUT_FOLDER = "GLIM3_114D"
        SELFTEST_ONLY = os.environ.get("GLIM114D_BUNDLE_SELFTEST") == "1"
        '''
    )
    constants = (
        "\nEXPECTED_CORPUS_SHA256 = " + repr(corpus_sha256) + "\n"
        + "EXPECTED_FILE_SHA256 = " + repr(file_hashes) + "\n"
        + "EXPECTED_CRITICAL_SHA256 = " + repr(critical_sha256) + "\n"
        + "EXPECTED_BOOTSTRAP = " + repr(bootstrap_reference) + "\n"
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
                    f"해시 불일치: {path}\\nexpected={expected}\\nactual={actual}"
                )


        def extract_locked_bundle(workdir: Path) -> None:
            bundle = base64.b85decode("".join(PAYLOAD_B85).encode("ascii"))
            if hashlib.sha256(bundle).hexdigest() != BUNDLE_SHA256:
                raise RuntimeError("embedded 114D bundle SHA-256 mismatch")
            bundle_path = workdir / "embedded_114d_bundle.zip"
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


        def canonical_sha256(payload: dict) -> str:
            encoded = json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            return hashlib.sha256(encoded).hexdigest()


        def critical_payload(result: dict) -> dict:
            relation = result["relation"]
            return {
                "verdict": result["verdict"],
                "verification": result["verification"],
                "preflight": result["preflight"],
                "graph": result["graph"],
                "relation": {
                    "queries": relation["queries"],
                    "aligned_correct": relation["aligned_correct"],
                    "aligned_accuracy": relation["aligned_accuracy"],
                    "unique_top1_rate": relation["unique_top1_rate"],
                    "ties_or_abstentions": relation["ties_or_abstentions"],
                    "control_accuracies": relation["control_accuracies"],
                    "control_p95_accuracy": relation["control_p95_accuracy"],
                    "control_max_accuracy": relation["control_max_accuracy"],
                    "strongest_control_index": relation[
                        "strongest_control_index"
                    ],
                    "aligned_minus_control_p95": relation[
                        "aligned_minus_control_p95"
                    ],
                    "aligned_minus_control_max": relation[
                        "aligned_minus_control_max"
                    ],
                },
                "replay": result["replay"],
                "integrity": result["integrity"],
                "efficiency": result["efficiency"],
                "score_samples": result["score_samples"],
                "pair_outcomes": result["pair_outcomes"],
                "gates": result["gates"],
            }


        def locate_or_upload(name: str, files_module) -> Path:
            search_dirs = (
                Path("/content/drive/MyDrive/GLIM3_114D"),
                Path("/content/drive/MyDrive"),
                Path("/content"),
            )
            for directory in search_dirs:
                candidate = directory / name
                if candidate.is_file():
                    print(f"[FOUND] {candidate}")
                    return candidate.resolve()
            print(f"[UPLOAD] {name}을 선택해줘. 1.17GB라 Drive 배치를 권장해.")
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
            workdir = Path(
                tempfile.mkdtemp(prefix="GLIM3_114D_BUNDLE_TEST_")
            ).resolve()
            extract_locked_bundle(workdir)
            compile_locked_sources(workdir)
            subprocess.run(
                [
                    sys.executable,
                    str(workdir / ENTRY_NAME),
                    "--self-test",
                ],
                cwd=workdir,
                check=True,
            )
            local_reference = json.loads(
                (workdir / REFERENCE_114D).read_text(encoding="utf-8")
            )
            actual = canonical_sha256(critical_payload(local_reference))
            if actual != EXPECTED_CRITICAL_SHA256:
                raise RuntimeError("embedded local reference fingerprint mismatch")
            print("✅ GLIM3 114D BUNDLE SELF-TEST PASS")
            raise SystemExit(0)

        try:
            from google.colab import drive, files
        except Exception as error:
            raise RuntimeError("이 셀은 Google Colab에서 실행해야 해.") from error

        drive.mount("/content/drive", force_remount=False)
        run_stamp = time.strftime("%Y%m%d_%H%M%S")
        workdir = Path(f"/content/GLIM3_114D_RUN_{run_stamp}").resolve()
        workdir.mkdir(parents=True, exist_ok=False)
        extract_locked_bundle(workdir)


        print("[2/8] Locked corpus discovery")
        corpus_path = locate_or_upload(CORPUS_NAME, files)
        verify_hash(corpus_path, EXPECTED_CORPUS_SHA256)


        print("[3/8] CPU/runtime audit")
        import numpy as np
        print(f"[PYTHON] {sys.version}")
        print(f"[NUMPY] {np.__version__}")
        print(f"[PLATFORM] {platform.platform()}")
        compile_locked_sources(workdir)


        print("[4/8] Output setup")
        output_dir = Path("/content/drive/MyDrive") / OUTPUT_FOLDER
        output_dir.mkdir(parents=True, exist_ok=True)
        result_path = output_dir / "glim3_114d_colab_confirmation_results.json"
        log_path = output_dir / "glim3_114d_colab_confirmation_stdout.txt"
        environment_path = output_dir / "glim3_114d_colab_environment.json"
        summary_path = output_dir / "glim3_114d_colab_confirmation_summary.json"
        environment = {
            "timestamp": run_stamp,
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "corpus_sha256": sha256_file(corpus_path),
            "bundle_sha256": BUNDLE_SHA256,
            "source_sha256": EXPECTED_FILE_SHA256,
            "critical_reference_sha256": EXPECTED_CRITICAL_SHA256,
        }
        environment_path.write_text(
            json.dumps(environment, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


        print("[5/8] Locked self-test")
        subprocess.run(
            [sys.executable, str(workdir / ENTRY_NAME), "--self-test"],
            cwd=workdir,
            check=True,
        )


        print("[6/8] Locked 114D execution — 시간 제한 없이 끝까지 실행")
        command = [
            sys.executable,
            str(workdir / ENTRY_NAME),
            "--corpus",
            str(corpus_path),
            "--korlex-root",
            str(workdir / KORLEX_ROOT),
            "--card",
            str(workdir / "GLIM3_114D_실험카드.md"),
            "--source-114c",
            str(workdir / REFERENCE_114C),
            "--results",
            str(result_path),
        ]
        return_code = run_streaming(command, workdir, log_path)
        if return_code != 0:
            raise RuntimeError(
                f"114D 실행 오류(return code={return_code}). 로그: {log_path}"
            )
        if not result_path.is_file():
            raise FileNotFoundError(result_path)


        print("[7/8] Locked result fingerprint")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        local_reference = json.loads(
            (workdir / REFERENCE_114D).read_text(encoding="utf-8")
        )
        critical_sha256 = canonical_sha256(critical_payload(result))
        local_critical_sha256 = canonical_sha256(
            critical_payload(local_reference)
        )
        bootstrap = result["relation"][
            "component_bootstrap_vs_strongest_control"
        ]
        bootstrap_drift = {
            key: bootstrap[key] - EXPECTED_BOOTSTRAP[key]
            for key in ("mean", "ci95_low", "ci95_high")
        }
        exact_fingerprint = (
            critical_sha256 == EXPECTED_CRITICAL_SHA256
            and local_critical_sha256 == EXPECTED_CRITICAL_SHA256
        )
        bootstrap_close = all(
            abs(value) <= 1e-12 for value in bootstrap_drift.values()
        )
        confirmation_pass = (
            result["gates"]["passed"]
            and result["verdict"] == "RAW4_SEMANTIC_EVENT_REPLAY_PASS"
            and exact_fingerprint
            and bootstrap_close
        )
        summary = {
            "confirmation_verdict": (
                "LOCKED_114D_COLAB_CONFIRMATION_PASS"
                if confirmation_pass
                else "LOCKED_114D_COLAB_CONFIRMATION_FAIL"
            ),
            "scientific_verdict": result["verdict"],
            "all_registered_gates_passed": result["gates"]["passed"],
            "critical_fingerprint_exact": exact_fingerprint,
            "critical_sha256": critical_sha256,
            "expected_critical_sha256": EXPECTED_CRITICAL_SHA256,
            "bootstrap_drift": bootstrap_drift,
            "bootstrap_within_1e_12": bootstrap_close,
            "relation_accuracy": result["relation"]["aligned_accuracy"],
            "control_p95_accuracy": result["relation"][
                "control_p95_accuracy"
            ],
            "relation_gap": result["relation"][
                "aligned_minus_control_p95"
            ],
            "bootstrap_ci95_low": bootstrap["ci95_low"],
            "exact_entity_replay": result["replay"][
                "exact_entity_replay_accuracy"
            ],
            "packed_xnor_mismatches": result["integrity"][
                "packed_xnor_mismatches"
            ],
            "address_collisions": result["integrity"][
                "exact_address_collisions"
            ],
            "result_file": str(result_path),
            "stdout_file": str(log_path),
            "environment_file": str(environment_path),
        }
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))


        print("[8/8] Final confirmation")
        if confirmation_pass:
            print("\\n✅ GLIM3 114D LOCKED COLAB CONFIRMATION PASS")
        else:
            print("\\n❌ GLIM3 114D LOCKED COLAB CONFIRMATION FAIL")
            print("결과 JSON은 저장됐어. 코드 오류와 과학 게이트 실패를 summary에서 분리해.")
        '''
    )
    return header + constants + payload_lines + "\n" + body


def main() -> None:
    names = embedded_files()
    missing = [name for name in names if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(missing)
    reference = json.loads(
        (ROOT / REFERENCE_114D).read_text(encoding="utf-8")
    )
    corpus_sha256 = reference["source"]["corpus_sha256"]
    critical = critical_payload(reference)
    critical_sha256 = canonical_sha256(critical)
    bootstrap = reference["relation"][
        "component_bootstrap_vs_strongest_control"
    ]
    bootstrap_reference = {
        key: bootstrap[key] for key in ("mean", "ci95_low", "ci95_high")
    }
    bundle, hashes = build_zip(names)
    source = runner_source(
        bundle,
        hashes,
        corpus_sha256,
        critical_sha256,
        bootstrap_reference,
    )
    RUNNER_PATH.write_text(source, encoding="utf-8", newline="\n")
    manifest = {
        "runner": RUNNER_PATH.name,
        "runner_sha256": sha256_file(RUNNER_PATH),
        "embedded_bundle_sha256": sha256_bytes(bundle),
        "embedded_bundle_bytes": len(bundle),
        "runner_bytes": RUNNER_PATH.stat().st_size,
        "corpus_name": CORPUS_NAME,
        "corpus_sha256": corpus_sha256,
        "critical_reference_sha256": critical_sha256,
        "bootstrap_reference": bootstrap_reference,
        "embedded_files": hashes,
        "experiment": {
            "selection_chars": 200_000_000,
            "collision_chars": 450_000_000,
            "vocabulary": 20_000,
            "graph_top_k": 16,
            "edge_weight_bits": 4,
            "signature_bits": 256,
            "episode_width": 8,
            "episodes": 144,
            "controls_per_episode": 32,
            "timeout": None,
            "gpu_required": False,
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
