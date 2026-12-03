#!/usr/bin/env python3
"""GLIM-J11: exact submitted-image serving-path equivalence audit.

Experiment card
---------------
Question:
    Does the submitted Docker image produce the same inputs and scores through
    batch inference and the official-style ``/v1/chat/completions`` path?
Invariant:
    Published Docker image, packaged checkpoint, thresholds, rationale engine,
    validation order, seed 42, and temperature 0.
Branch:
    No model branch. Compare batch-size 64 inference with 400 sequential HTTP
    requests after the production chat parser.
Control:
    Use the same resident scorer instance and compare parsed prompt/essay text,
    continuous predictions, integer scores, rationales, and labelled metrics.
Metrics:
    Input equality, maximum continuous-score delta, integer mismatch count,
    batch/HTTP RMSE and Spearman, response schema, and canonical hashes.
Gate:
    All inputs and 1,200 integer scores must match. Continuous delta must be at
    most 1e-4. Otherwise serving is not acquitted and training must not proceed.
Claim boundary:
    A pass rules out the reproduced serving-path and batch-size mismatch on the
    labelled validation set. It does not prove that hidden test topics match the
    training distribution.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch


if Path("/app").is_dir():
    sys.path.insert(0, "/app")

import GLIM_J_10_COLAB as j10  # noqa: E402
from GLIM_J_00_COLAB import apply_thresholds, compute_metrics, set_seed  # noqa: E402
from GLIM_J_08_COLAB import DOMAINS, prediction_record, validate_record  # noqa: E402
from GLIM_J_09_COLAB import LoadedFinalScorer, atomic_json_dump, load_manifest  # noqa: E402


CODE_VERSION = "GLIM_J_11"
CONTINUOUS_TOLERANCE = 1e-4
SYSTEM_PROMPT = (
    "논증적 글의 내용, 조직, 표현을 각각 1~5점 정수로 평가하라. "
    "응답은 content, organization, expression과 각 score, rationale을 "
    "포함하는 첫 번째 JSON 객체 하나여야 한다. 예시 표기 {score}는 "
    "실제 응답에 출력하지 않는다."
)


def read_labelled_rows(path: str | Path) -> tuple[list[dict], np.ndarray]:
    normalized = j10.load_input_rows(path)
    raw_rows = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                raw_rows.append(json.loads(line))
    if len(raw_rows) != len(normalized):
        raise AssertionError("raw and normalized row counts differ")
    targets = []
    for index, (raw, row) in enumerate(zip(raw_rows, normalized)):
        if str(raw.get("id", raw.get("essay_id"))) != row["essay_id"]:
            raise AssertionError(f"row {index}: normalized id mismatch")
        score = raw.get("score", raw.get("human_score"))
        if not isinstance(score, dict):
            raise AssertionError(f"row {index}: labelled score object missing")
        targets.append([float(score[domain]) for domain in DOMAINS])
    return normalized, np.asarray(targets, dtype=np.float64)


class CapturingScorer(LoadedFinalScorer):
    """Production scorer with non-mutating observation of continuous outputs."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.captured_predictions: list[np.ndarray] = []
        self.captured_inputs: list[dict] = []

    def records(self, examples, batch_size=None) -> list[dict]:
        predictions = self.continuous_predictions(examples, batch_size)
        self.captured_predictions.append(predictions.copy())
        self.captured_inputs.extend(
            {
                "essay_id": str(example.essay_id),
                "prompt_text": str(example.prompt),
                "essay_text": str(example.essay),
            }
            for example in examples
        )
        integer = apply_thresholds(predictions, self.thresholds)
        records = [
            prediction_record(example, scores)
            for example, scores in zip(examples, integer)
        ]
        for record, example in zip(records, examples):
            validate_record(record, example.essay)
        return records

    def clear_capture(self) -> None:
        self.captured_predictions.clear()
        self.captured_inputs.clear()


def judge_matrix(records: list[dict]) -> np.ndarray:
    return np.asarray(
        [
            [int(record["judge"][domain]["score"]) for domain in DOMAINS]
            for record in records
        ],
        dtype=np.int64,
    )


def rationale_matrix(records: list[dict]) -> list[list[str]]:
    return [
        [str(record["judge"][domain]["rationale"]) for domain in DOMAINS]
        for record in records
    ]


def post_json(url: str, payload: dict, timeout: float = 120.0) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP status {response.status}")
        return json.loads(response.read().decode("utf-8"))


def audit_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest, _ = load_manifest(args.manifest)
    set_seed(int(manifest["inference"]["seed"]))
    rows, targets = read_labelled_rows(args.data)
    if len(rows) != args.expected_count:
        raise AssertionError(
            f"expected {args.expected_count} examples, received {len(rows)}"
        )
    device = torch.device(args.device)
    scorer = CapturingScorer(manifest, device, args.batch_size)
    examples = j10.examples_from_rows(rows)

    start = time.perf_counter()
    batch_records = scorer.records(examples, args.batch_size)
    batch_seconds = time.perf_counter() - start
    batch_continuous = np.concatenate(scorer.captured_predictions, axis=0)
    batch_inputs = list(scorer.captured_inputs)
    scorer.clear_capture()

    handler = j10.build_server_handler(
        manifest, device, args.model_name, scorer
    )
    server = j10.ReusableThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    http_records = []
    start = time.perf_counter()
    try:
        url = (
            f"http://127.0.0.1:{server.server_address[1]}"
            "/v1/chat/completions"
        )
        for index, row in enumerate(rows):
            user_content = (
                f"[prompt_text]\n{row['prompt_text']}\n\n"
                f"[essay_text]\n{row['essay_text']}"
            )
            payload = {
                "model": args.model_name,
                "essay_id": row["essay_id"],
                "temperature": 0,
                "seed": 42,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
            }
            envelope = post_json(url, payload, args.http_timeout)
            raw = envelope["choices"][0]["message"]["content"]
            judge = json.loads(raw)
            j10.validate_judge(judge, row["essay_text"])
            http_records.append({"essay_id": row["essay_id"], "judge": judge})
            if (index + 1) % 25 == 0 or index + 1 == len(rows):
                print(f"[HTTP-AUDIT] {index + 1}/{len(rows)}", flush=True)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
    http_seconds = time.perf_counter() - start

    http_continuous = np.concatenate(scorer.captured_predictions, axis=0)
    http_inputs = list(scorer.captured_inputs)
    if batch_continuous.shape != http_continuous.shape:
        raise AssertionError("batch and HTTP prediction shapes differ")

    input_mismatches = []
    for index, (source, batch_seen, http_seen) in enumerate(
        zip(rows, batch_inputs, http_inputs)
    ):
        expected = {
            "essay_id": source["essay_id"],
            "prompt_text": source["prompt_text"],
            "essay_text": source["essay_text"],
        }
        if batch_seen != expected or http_seen != expected:
            input_mismatches.append(
                {
                    "index": index,
                    "essay_id": source["essay_id"],
                    "expected_lengths": [
                        len(expected["prompt_text"]), len(expected["essay_text"])
                    ],
                    "batch_lengths": [
                        len(batch_seen["prompt_text"]),
                        len(batch_seen["essay_text"]),
                    ],
                    "http_lengths": [
                        len(http_seen["prompt_text"]),
                        len(http_seen["essay_text"]),
                    ],
                }
            )

    batch_integer = judge_matrix(batch_records)
    http_integer = judge_matrix(http_records)
    integer_mask = batch_integer != http_integer
    continuous_delta = np.abs(batch_continuous - http_continuous)
    rationale_equal = rationale_matrix(batch_records) == rationale_matrix(http_records)
    mismatch_examples = []
    for index in np.where(integer_mask.any(axis=1))[0].tolist():
        mismatch_examples.append(
            {
                "index": index,
                "essay_id": rows[index]["essay_id"],
                "batch_continuous": batch_continuous[index].tolist(),
                "http_continuous": http_continuous[index].tolist(),
                "batch_integer": batch_integer[index].tolist(),
                "http_integer": http_integer[index].tolist(),
            }
        )

    gate_pass = (
        not input_mismatches
        and int(integer_mask.sum()) == 0
        and bool(rationale_equal)
        and float(continuous_delta.max(initial=0.0)) <= CONTINUOUS_TOLERANCE
    )
    audit = {
        "code_version": CODE_VERSION,
        "experiment": "submitted_image_batch_vs_official_chat_path",
        "invariants": {
            "manifest": str(args.manifest),
            "manifest_sha256": j10.sha256_file(args.manifest),
            "serving_code_version": j10.CODE_VERSION,
            "serving_source_sha256": j10.sha256_file(j10.__file__),
            "seed": int(manifest["inference"]["seed"]),
            "temperature": 0,
            "device": str(device),
            "batch_size": args.batch_size,
            "http_batch_size": 1,
            "examples": len(rows),
        },
        "equivalence": {
            "input_mismatch_examples": len(input_mismatches),
            "continuous_max_abs_delta": float(
                continuous_delta.max(initial=0.0)
            ),
            "continuous_mean_abs_delta": float(continuous_delta.mean()),
            "continuous_values_over_tolerance": int(
                (continuous_delta > CONTINUOUS_TOLERANCE).sum()
            ),
            "integer_mismatched_values": int(integer_mask.sum()),
            "integer_mismatched_examples": int(integer_mask.any(axis=1).sum()),
            "rationales_exactly_equal": bool(rationale_equal),
            "batch_canonical_sha256": j10.canonical_sha256(batch_records),
            "http_canonical_sha256": j10.canonical_sha256(http_records),
        },
        "labelled_metrics": {
            "batch_continuous": compute_metrics(targets, batch_continuous),
            "http_continuous": compute_metrics(targets, http_continuous),
            "batch_integer": compute_metrics(targets, batch_integer),
            "http_integer": compute_metrics(targets, http_integer),
        },
        "runtime": {
            "batch_seconds": batch_seconds,
            "http_seconds": http_seconds,
            "http_examples_per_second": len(rows) / max(http_seconds, 1e-9),
        },
        "gate": {
            "continuous_tolerance": CONTINUOUS_TOLERANCE,
            "pass": gate_pass,
            "verdict": (
                "SERVING_PATH_ACQUITTED" if gate_pass else "SERVING_PATH_SUSPECT"
            ),
            "next": (
                "Run J12 leave-one-prompt-out audit."
                if gate_pass
                else "Do not train. Repair and rerun serving-path audit."
            ),
        },
        "diagnostics": {
            "input_mismatches": input_mismatches[:20],
            "score_mismatches": mismatch_examples[:50],
        },
        "claim_boundary": (
            "A pass rules out the reproduced batch-versus-chat serving path on "
            "the labelled validation set; it does not establish hidden-test "
            "topic equivalence or generalization."
        ),
    }
    atomic_json_dump(batch_records, output_dir / "glim_j_11_batch_records.json")
    atomic_json_dump(http_records, output_dir / "glim_j_11_http_records.json")
    atomic_json_dump(audit, output_dir / "glim_j_11_audit.json")
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    print(
        f"[J11-{'PASS' if gate_pass else 'FAIL'}] "
        f"output={output_dir / 'glim_j_11_audit.json'}",
        flush=True,
    )
    if not gate_pass:
        raise SystemExit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument(
        "--manifest", default="/app/model/glim_j_final_manifest.json"
    )
    audit.add_argument("--data", required=True)
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--device", default="cuda")
    audit.add_argument("--batch-size", type=int, default=64)
    audit.add_argument("--expected-count", type=int, default=400)
    audit.add_argument("--model-name", default="glim-hangul-binary-lm-v1")
    audit.add_argument("--http-timeout", type=float, default=120.0)
    audit.set_defaults(function=audit_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
