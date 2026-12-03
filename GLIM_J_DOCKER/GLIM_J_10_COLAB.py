#!/usr/bin/env python3
"""GLIM-J10: competition-format inference and final compliance audit.

This is the final competition wrapper. It supports:

1. batch submission output: ``[{"essay_id": ..., "judge": ...}, ...]``
2. one-request response: ``{"content": ..., "organization": ..., "expression": ...}``
3. full structural, grounding, determinism, latency, and memory audit

The official service adapter may later wrap ``score_one`` without changing the
scorer or output construction.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Sequence

import torch

import GLIM_J_08_COLAB as j08_module
import GLIM_J_09_COLAB as j09_module
from GLIM_J_00_COLAB import EssayExample, load_jsonl, set_seed
from GLIM_J_08_COLAB import DOMAINS, QUOTE_PATTERN, validate_record
from GLIM_J_09_COLAB import (
    CODE_VERSION as J09_CODE_VERSION,
    LoadedFinalScorer,
    atomic_json_dump,
    generate_records,
    load_manifest,
    sha256_file,
)


CODE_VERSION = "GLIM_J_10B"
KOREAN_PATTERN = re.compile(r"[가-힣]")
MIN_KOREAN_EXPLANATION_CHARS = 8
OFFICIAL_USER_PATTERN = re.compile(
    r"\[prompt_text\]\s*(.*?)\s*\[essay_text\]\s*(.*)\Z",
    re.DOTALL,
)


def canonical_sha256(payload) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: str | Path):
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def normalize_input_mapping(source: dict, default_id: str | None = None) -> dict:
    if not isinstance(source, dict):
        raise AssertionError("input item must be a JSON object")
    essay_id = source.get("essay_id", source.get("id", default_id))
    prompt_text = source.get("prompt_text", source.get("prompt"))
    essay_text = source.get("essay_text", source.get("essay"))
    missing = []
    if essay_id is None:
        missing.append("essay_id/id")
    if prompt_text is None:
        missing.append("prompt_text/prompt")
    if essay_text is None:
        missing.append("essay_text/essay")
    if missing:
        raise AssertionError(f"input item missing fields: {missing}")
    normalized_prompt = str(prompt_text).strip()
    normalized_essay = str(essay_text).strip()
    if not normalized_prompt or not normalized_essay:
        raise AssertionError("prompt_text and essay_text must not be blank")
    return {
        "essay_id": str(essay_id),
        "prompt_text": normalized_prompt,
        "essay_text": " " + normalized_essay,
        "prompt_num": source.get("prompt_num"),
    }


def load_input_rows(path: str | Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            source = json.loads(line)
            try:
                normalized = normalize_input_mapping(source)
            except AssertionError as error:
                raise AssertionError(
                    f"input line {line_number}: {error}"
                ) from error
            rows.append(normalized)
    if not rows:
        raise AssertionError("input JSONL is empty")
    return rows


def validate_judge(judge: dict, essay: str) -> dict:
    if set(judge) != set(DOMAINS):
        raise AssertionError(f"judge keys mismatch: {sorted(judge)}")
    quote_count = 0
    korean_rationales = 0
    for domain in DOMAINS:
        item = judge[domain]
        if set(item) != {"score", "rationale"}:
            raise AssertionError(f"{domain} output keys mismatch")
        score = item["score"]
        rationale = item["rationale"]
        if type(score) is not int or not 1 <= score <= 5:
            raise AssertionError(f"{domain} score must be integer 1..5")
        if not isinstance(rationale, str) or not rationale.strip():
            raise AssertionError(f"{domain} rationale is empty")
        if "```" in rationale:
            raise AssertionError(f"{domain} rationale contains markdown fence")
        if f"{score}점" not in rationale:
            raise AssertionError(f"{domain} rationale does not justify its score")
        excerpts = QUOTE_PATTERN.findall(rationale)
        if not excerpts:
            raise AssertionError(f"{domain} rationale has no exact evidence")
        explanation = QUOTE_PATTERN.sub("", rationale)
        korean_explanation_chars = len(KOREAN_PATTERN.findall(explanation))
        if korean_explanation_chars < MIN_KOREAN_EXPLANATION_CHARS:
            raise AssertionError(
                f"{domain} rationale explanation is not sufficiently Korean"
            )
        korean_rationales += 1
        for excerpt in excerpts:
            if excerpt not in essay:
                raise AssertionError(
                    f"{domain} rationale contains ungrounded quote: {excerpt!r}"
                )
            quote_count += 1
    return {
        "quote_count": quote_count,
        "korean_rationales": korean_rationales,
    }


def audit_submission(
    input_rows: Sequence[dict],
    submission: Sequence[dict],
    expected_count: int | None = None,
) -> dict:
    if not isinstance(submission, list):
        raise AssertionError("batch submission must be one JSON array")
    if expected_count is not None and len(submission) != expected_count:
        raise AssertionError(
            f"expected {expected_count} outputs, received {len(submission)}"
        )
    if len(submission) != len(input_rows):
        raise AssertionError(
            f"input/output count mismatch: {len(input_rows)} != {len(submission)}"
        )
    input_ids = [str(row["essay_id"]) for row in input_rows]
    output_ids = [str(row.get("essay_id")) for row in submission]
    if len(set(input_ids)) != len(input_ids):
        raise AssertionError("input essay_id values are not unique")
    if len(set(output_ids)) != len(output_ids):
        raise AssertionError("output essay_id values are not unique")
    if output_ids != input_ids:
        raise AssertionError("output essay_id order differs from input order")

    quote_count = 0
    korean_rationales = 0
    score_histograms = {
        domain: {str(score): 0 for score in range(1, 6)} for domain in DOMAINS
    }
    for source, record in zip(input_rows, submission):
        if set(record) != {"essay_id", "judge"}:
            raise AssertionError("submission record has missing or extra keys")
        validate_record(record, str(source["essay_text"]))
        detail = validate_judge(record["judge"], str(source["essay_text"]))
        quote_count += detail["quote_count"]
        korean_rationales += detail["korean_rationales"]
        for domain in DOMAINS:
            score = record["judge"][domain]["score"]
            score_histograms[domain][str(score)] += 1
    return {
        "records": len(submission),
        "unique_ids": len(set(output_ids)),
        "input_order_preserved": True,
        "schema_pass_rate": 1.0,
        "integer_score_pass_rate": 1.0,
        "korean_rationale_pass_rate": korean_rationales
        / max(len(submission) * len(DOMAINS), 1),
        "grounded_quote_pass_rate": 1.0,
        "quoted_spans": quote_count,
        "score_histograms": score_histograms,
        "canonical_sha256": canonical_sha256(submission),
    }


def examples_from_rows(rows: Sequence[dict]) -> list[EssayExample]:
    return [
        EssayExample(
            essay_id=str(row["essay_id"]),
            prompt=str(row["prompt_text"]),
            essay=str(row["essay_text"]),
            prompt_group=str(row.get("prompt_num", row["prompt_text"])),
            scores=None,
        )
        for row in rows
    ]


def parse_official_user_content(content: str, essay_id: str = "chat-request") -> dict:
    if not isinstance(content, str):
        raise AssertionError("user message content must be a string")
    match = OFFICIAL_USER_PATTERN.search(content.strip())
    if not match:
        raise AssertionError(
            "user content must contain [prompt_text] and [essay_text] sections"
        )
    prompt_text = match.group(1).strip()
    essay_text = match.group(2).strip()
    if not prompt_text or not essay_text:
        raise AssertionError("prompt_text and essay_text must not be empty")
    return {
        "essay_id": str(essay_id),
        "prompt_text": prompt_text,
        "essay_text": " " + essay_text,
    }


def request_from_chat_payload(payload: dict) -> dict:
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise AssertionError("chat payload requires a non-empty messages list")
    user_messages = [
        message
        for message in messages
        if isinstance(message, dict) and message.get("role") == "user"
    ]
    if not user_messages:
        raise AssertionError("chat payload has no user message")
    content = user_messages[-1].get("content")
    if isinstance(content, list):
        text_parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        content = "\n".join(text_parts)
    essay_id = payload.get("essay_id", payload.get("id", "chat-request"))
    return parse_official_user_content(content, str(essay_id))


def chat_response_payload(judge: dict, model_name: str, request: dict) -> dict:
    response_id = canonical_sha256(
        {
            "model": model_name,
            "essay_id": request["essay_id"],
            "prompt_text": request["prompt_text"],
            "essay_text": request["essay_text"],
            "judge": judge,
        }
    )[:24]
    return {
        "id": f"chatcmpl-glim-{response_id}",
        "object": "chat.completion",
        "created": 0,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        judge, ensure_ascii=False, separators=(",", ":")
                    ),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def run_inference(
    manifest: dict,
    examples: Sequence[EssayExample],
    device: torch.device,
    batch_size: int | None,
    scorer: LoadedFinalScorer | None = None,
) -> tuple[list[dict], dict]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    records = generate_records(
        manifest, examples, device, batch_size, scorer
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    runtime = {
        "device": str(device),
        "examples": len(records),
        "elapsed_seconds": elapsed,
        "examples_per_second": len(records) / max(elapsed, 1e-9),
        "estimated_hours_for_400": elapsed * 400
        / max(len(records), 1)
        / 3600,
        "peak_gpu_bytes": (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else 0
        ),
    }
    return records, runtime


def predict_command(args: argparse.Namespace) -> None:
    manifest, _ = load_manifest(args.manifest)
    set_seed(int(manifest["inference"]["seed"]))
    rows = load_input_rows(args.data)
    examples = examples_from_rows(rows)
    scorer = LoadedFinalScorer(
        manifest, torch.device(args.device), args.batch_size
    )
    records, runtime = run_inference(
        manifest,
        examples,
        scorer.device,
        args.batch_size,
        scorer,
    )
    audit = audit_submission(rows, records, args.expected_count)
    atomic_json_dump(records, args.output)
    print(json.dumps({"audit": audit, "runtime": runtime}, ensure_ascii=False))
    print(
        f"[SAVE] official_submission={args.output} "
        f"file_sha256={sha256_file(args.output)}"
    )


def score_one(
    manifest: dict,
    request: dict,
    device: torch.device,
    batch_size: int | None = 1,
    scorer: LoadedFinalScorer | None = None,
) -> dict:
    rows = [request]
    examples = examples_from_rows(rows)
    records, _ = run_inference(
        manifest, examples, device, batch_size, scorer
    )
    judge = records[0]["judge"]
    validate_judge(judge, str(request["essay_text"]))
    return judge


def score_one_command(args: argparse.Namespace) -> None:
    manifest, _ = load_manifest(args.manifest)
    set_seed(int(manifest["inference"]["seed"]))
    request = read_json(args.input) if args.input else json.load(sys.stdin)
    request = normalize_input_mapping(request, default_id="single-request")
    scorer = LoadedFinalScorer(manifest, torch.device(args.device), 1)
    judge = score_one(manifest, request, scorer.device, 1, scorer)
    text = json.dumps(judge, ensure_ascii=False, separators=(",", ":"))
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def score_chat_command(args: argparse.Namespace) -> None:
    manifest, _ = load_manifest(args.manifest)
    set_seed(int(manifest["inference"]["seed"]))
    payload = read_json(args.input) if args.input else json.load(sys.stdin)
    request = request_from_chat_payload(payload)
    scorer = LoadedFinalScorer(manifest, torch.device(args.device), 1)
    judge = score_one(manifest, request, scorer.device, 1, scorer)
    response = chat_response_payload(
        judge, payload.get("model", "GLIM-J10"), request
    )
    text = json.dumps(response, ensure_ascii=False, separators=(",", ":"))
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def build_server_handler(
    manifest: dict,
    device: torch.device,
    model_name: str,
    scorer: LoadedFinalScorer,
):
    inference_lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = "GLIM-J10/1.0"

        def send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(
                payload, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in {"/health", "/healthz"}:
                self.send_json(
                    200,
                    {
                        "status": "ok",
                        "model": model_name,
                        "code_version": CODE_VERSION,
                    },
                )
                return
            if self.path == "/v1/models":
                self.send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_name,
                                "object": "model",
                                "owned_by": "GLIM",
                            }
                        ],
                    },
                )
                return
            self.send_json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send_json(404, {"error": {"message": "not found"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 16 * 1024 * 1024:
                    raise AssertionError("invalid request body size")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                request = request_from_chat_payload(payload)
                with inference_lock:
                    set_seed(int(manifest["inference"]["seed"]))
                    judge = score_one(
                        manifest, request, device, 1, scorer
                    )
                response = chat_response_payload(
                    judge, payload.get("model", model_name), request
                )
                self.send_json(200, response)
            except Exception as error:
                self.send_json(
                    400,
                    {
                        "error": {
                            "message": str(error),
                            "type": type(error).__name__,
                        }
                    },
                )

        def log_message(self, format: str, *args) -> None:
            print(
                f"[HTTP] {self.address_string()} "
                + (format % args),
                flush=True,
            )

    return Handler


def serve_command(args: argparse.Namespace) -> None:
    manifest, _ = load_manifest(args.manifest)
    device = torch.device(args.device)
    model_name = args.model_name
    scorer = LoadedFinalScorer(manifest, device, 1)
    handler = build_server_handler(manifest, device, model_name, scorer)
    server = ReusableThreadingHTTPServer((args.host, args.port), handler)
    print(
        f"[SERVE] http://{args.host}:{args.port}/v1/chat/completions "
        f"model={model_name} device={device}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def audit_command(args: argparse.Namespace) -> None:
    rows = load_input_rows(args.data)
    submission = read_json(args.submission)
    report = audit_submission(rows, submission, args.expected_count)
    atomic_json_dump(report, args.output)
    print(json.dumps(report, ensure_ascii=False))
    print(f"[SAVE] compliance_audit={args.output}")


def finalize_command(args: argparse.Namespace) -> None:
    manifest, _ = load_manifest(args.manifest)
    if manifest.get("code_version") != J09_CODE_VERSION:
        raise RuntimeError("J09 manifest mismatch")
    seed = int(manifest["inference"]["seed"])
    rows = load_input_rows(args.data)
    examples = examples_from_rows(rows)
    device = torch.device(args.device)
    scorer = LoadedFinalScorer(manifest, device, args.batch_size)

    set_seed(seed)
    first_records, runtime = run_inference(
        manifest, examples, device, args.batch_size, scorer
    )
    first_audit = audit_submission(rows, first_records, args.expected_count)

    repeat_count = min(args.determinism_examples, len(examples))
    set_seed(seed)
    repeat_records, repeat_runtime = run_inference(
        manifest, examples[:repeat_count], device, args.batch_size, scorer
    )
    set_seed(seed)
    repeat_records_2, repeat_runtime_2 = run_inference(
        manifest,
        examples[:repeat_count],
        device,
        args.batch_size,
        scorer,
    )
    deterministic = canonical_sha256(repeat_records) == canonical_sha256(
        repeat_records_2
    )
    if not deterministic:
        raise AssertionError("same-seed deterministic replay failed")

    sequential_count = min(args.sequential_examples, len(examples))
    set_seed(seed)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    sequential_started = time.perf_counter()
    sequential_records = []
    for example in examples[:sequential_count]:
        sequential_records.extend(
            generate_records(
                manifest,
                [example],
                device,
                batch_size=1,
                scorer=scorer,
            )
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    sequential_elapsed = time.perf_counter() - sequential_started
    sequential_runtime = {
        "examples": sequential_count,
        "elapsed_seconds": sequential_elapsed,
        "examples_per_second": sequential_count
        / max(sequential_elapsed, 1e-9),
        "estimated_hours_for_400": sequential_elapsed
        * 400
        / max(sequential_count, 1)
        / 3600,
        "canonical_sha256": canonical_sha256(sequential_records),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    submission_path = output_dir / "glim_j_10_official_submission.json"
    report_path = output_dir / "glim_j_10_final_audit.json"
    atomic_json_dump(first_records, submission_path)
    file_hash = sha256_file(submission_path)

    report = {
        "code_version": CODE_VERSION,
        "source_code": {
            Path(j08_module.__file__).name: sha256_file(j08_module.__file__),
            Path(j09_module.__file__).name: sha256_file(j09_module.__file__),
            Path(__file__).name: sha256_file(__file__),
        },
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "submission": str(submission_path),
        "submission_file_sha256": file_hash,
        "submission_canonical_sha256": first_audit["canonical_sha256"],
        "compliance": first_audit,
        "runtime": runtime,
        "sequential_chat_runtime": sequential_runtime,
        "determinism": {
            "seed": seed,
            "examples": repeat_count,
            "pass": deterministic,
            "first_sha256": canonical_sha256(repeat_records),
            "second_sha256": canonical_sha256(repeat_records_2),
            "first_runtime": repeat_runtime,
            "second_runtime": repeat_runtime_2,
        },
        "competition_constraints": {
            "temperature_zero": manifest["inference"]["temperature"] == 0,
            "seed_42": seed == 42,
            "single_gpu": True,
            "external_api": False,
            "estimated_under_4_hours": max(
                runtime["estimated_hours_for_400"],
                sequential_runtime["estimated_hours_for_400"],
            )
            < 4.0,
            "peak_under_48gb": runtime["peak_gpu_bytes"] < 48 * 1024**3
            if device.type == "cuda"
            else None,
        },
        "adapter_boundary": (
            "The scorer and JSON construction are final. A platform-specific "
            "HTTP/OpenAI-compatible wrapper may be added when its exact contract "
            "is published, without changing model outputs."
        ),
    }
    if not report["competition_constraints"]["estimated_under_4_hours"]:
        raise AssertionError("estimated 400-example inference exceeds four hours")
    if report["competition_constraints"]["peak_under_48gb"] is False:
        raise AssertionError("peak GPU memory exceeds 48GB")
    atomic_json_dump(report, report_path)
    print(json.dumps(report, ensure_ascii=False))
    print(f"[SAVE] final_submission={submission_path} audit={report_path}")


def self_test_command(args: argparse.Namespace) -> None:
    rows = [
        {
            "essay_id": "a",
            "prompt_text": "주제",
            "essay_text": "첫 문장에서 주장을 제시한다. 따라서 마지막 문장에서 결론을 정리한다.",
        }
    ]
    submission = [
        {
            "essay_id": "a",
            "judge": {
                domain: {
                    "score": 3,
                    "rationale": (
                        "「첫 문장에서 주장을 제시한다.」가 실제 본문에서 확인되며 "
                        f"{domain} 기준을 부분적으로 충족하여 3점으로 판단했다."
                    ),
                }
                for domain in DOMAINS
            },
        }
    ]
    report = audit_submission(rows, submission, expected_count=1)
    if report["records"] != 1 or report["grounded_quote_pass_rate"] != 1.0:
        raise AssertionError("submission audit failed")
    output = Path(args.temp_dir) / "submission.json"
    atomic_json_dump(submission, output)
    if read_json(output) != submission:
        raise AssertionError("submission serialization failed")

    parsed = parse_official_user_content(
        "[prompt_text]\n주제\n[essay_text]\n"
        "첫 문장에서 주장을 제시한다. 따라서 마지막 문장에서 결론을 정리한다.",
        "chat-a",
    )
    if parsed["essay_id"] != "chat-a" or parsed["prompt_text"] != "주제":
        raise AssertionError("official prompt parser failed")
    chat_request = request_from_chat_payload(
        {
            "messages": [
                {"role": "system", "content": "채점하라."},
                {
                    "role": "user",
                    "content": (
                        "[prompt_text]\n주제\n[essay_text]\n"
                        "첫 문장에서 주장을 제시한다."
                    ),
                },
            ]
        }
    )
    if chat_request["essay_text"] != " 첫 문장에서 주장을 제시한다.":
        raise AssertionError("chat payload parser failed")
    envelope_a = chat_response_payload(
        submission[0]["judge"], "GLIM-J10", rows[0]
    )
    envelope_b = chat_response_payload(
        submission[0]["judge"], "GLIM-J10", rows[0]
    )
    if canonical_sha256(envelope_a) != canonical_sha256(envelope_b):
        raise AssertionError("chat response envelope is not deterministic")

    invalid_cases = []
    invalid_score = json.loads(json.dumps(submission, ensure_ascii=False))
    invalid_score[0]["judge"]["content"]["score"] = 3.5
    invalid_cases.append(invalid_score)
    invalid_quote = json.loads(json.dumps(submission, ensure_ascii=False))
    invalid_quote[0]["judge"]["content"]["rationale"] = (
        "「본문에 없는 문장」을 근거로 내용은 3점으로 판단했다."
    )
    invalid_cases.append(invalid_quote)
    invalid_non_korean = json.loads(json.dumps(submission, ensure_ascii=False))
    invalid_non_korean[0]["judge"]["content"]["rationale"] = (
        "「첫 문장에서 주장을 제시한다.」 supports the content score of 3점."
    )
    invalid_cases.append(invalid_non_korean)
    invalid_id = json.loads(json.dumps(submission, ensure_ascii=False))
    invalid_id[0]["essay_id"] = "wrong"
    invalid_cases.append(invalid_id)
    for invalid in invalid_cases:
        try:
            audit_submission(rows, invalid, expected_count=1)
        except AssertionError:
            continue
        raise AssertionError("compliance audit accepted an invalid submission")

    class FakeScorer:
        def records(self, examples, batch_size=None):
            return [
                {
                    "essay_id": example.essay_id,
                    "judge": submission[0]["judge"],
                }
                for example in examples
            ]

    import urllib.request

    test_manifest = {"inference": {"seed": 42}}
    handler = build_server_handler(
        test_manifest, torch.device("cpu"), "GLIM-J10-SELFTEST", FakeScorer()
    )
    server = ReusableThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(base_url + "/health", timeout=5) as response:
            health = json.loads(response.read().decode("utf-8"))
        if health.get("status") != "ok":
            raise AssertionError("HTTP health endpoint failed")
        request_body = json.dumps(
            {
                "model": "GLIM-J10-SELFTEST",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "[prompt_text]\n주제\n[essay_text]\n"
                            "첫 문장에서 주장을 제시한다. 따라서 마지막 문장에서 결론을 정리한다."
                        ),
                    }
                ],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        request = urllib.request.Request(
            base_url + "/v1/chat/completions",
            data=request_body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            chat_envelope = json.loads(response.read().decode("utf-8"))
        content = chat_envelope["choices"][0]["message"]["content"]
        returned_judge = json.loads(content)
        validate_judge(
            returned_judge,
            "첫 문장에서 주장을 제시한다. 따라서 마지막 문장에서 결론을 정리한다.",
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    print("[SELF-TEST] GLIM_J_10 PASS")


def pipeline_command(args: argparse.Namespace) -> None:
    script_dir = Path(args.script_dir)
    python = sys.executable
    j05 = script_dir / "GLIM_J_05_COLAB.py"
    j06b = script_dir / "GLIM_J_06B_COLAB.py"
    j07 = script_dir / "GLIM_J_07_COLAB.py"
    j08 = script_dir / "GLIM_J_08_COLAB.py"
    j09 = script_dir / "GLIM_J_09_COLAB.py"
    j10 = script_dir / "GLIM_J_10_COLAB.py"
    for script in (j05, j06b, j07, j08, j09, j10):
        if not script.is_file():
            raise FileNotFoundError(f"pipeline script missing: {script}")

    commands = [[python, str(j05), "verify"]]
    supervised_checkpoint = Path(
        "/content/drive/MyDrive/GLIM_J_COMP/"
        "glim_j_06b_top2_supervised_best.pt"
    )
    if args.force_supervised or not supervised_checkpoint.is_file():
        commands.append([python, str(j06b), "train"])
    else:
        print(
            f"[PIPELINE-SKIP] existing supervised checkpoint="
            f"{supervised_checkpoint}",
            flush=True,
        )
    commands.extend([
        [python, str(j07), "self-test"],
        [
            python,
            str(j07),
            "compare",
            "--data",
            args.data,
            "--device",
            args.device,
        ],
        [python, str(j08), "self-test"],
        [
            python,
            str(j08),
            "audit",
            "--data",
            args.data,
            "--device",
            args.device,
        ],
        [
            python,
            str(j09),
            "self-test",
            "--temp-dir",
            str(script_dir / ".glim_j_09_self_test"),
        ],
        [python, str(j09), "export"],
        [
            python,
            str(j10),
            "self-test",
            "--temp-dir",
            str(script_dir / ".glim_j_10_self_test"),
        ],
        [
            python,
            str(j10),
            "finalize",
            "--data",
            args.data,
            "--device",
            args.device,
            "--expected-count",
            str(args.expected_count),
            "--determinism-examples",
            str(args.determinism_examples),
        ],
    ])
    started = time.time()
    for index, command in enumerate(commands, start=1):
        print(
            f"[PIPELINE] step={index}/{len(commands)} "
            + " ".join(command),
            flush=True,
        )
        if not args.dry_run:
            subprocess.run(command, check=True)
    if args.dry_run:
        print(f"[PIPELINE-DRY-RUN-PASS] steps={len(commands)}")
        return
    print(
        f"[PIPELINE-PASS] steps={len(commands)} "
        f"elapsed_seconds={time.time() - started:.1f}"
    )


def add_manifest_device(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--manifest",
        default=(
            "/content/drive/MyDrive/GLIM_J_COMP/GLIM_J_FINAL/"
            "glim_j_final_manifest.json"
        ),
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    predict = subparsers.add_parser("predict")
    add_manifest_device(predict)
    predict.add_argument("--data", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--batch-size", type=int)
    predict.add_argument("--expected-count", type=int)
    predict.set_defaults(function=predict_command)

    one = subparsers.add_parser("score-one")
    add_manifest_device(one)
    one.add_argument("--input")
    one.add_argument("--output")
    one.set_defaults(function=score_one_command)

    chat = subparsers.add_parser("score-chat")
    add_manifest_device(chat)
    chat.add_argument("--input")
    chat.add_argument("--output")
    chat.set_defaults(function=score_chat_command)

    serve = subparsers.add_parser("serve")
    add_manifest_device(serve)
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--model-name", default="GLIM-J10")
    serve.set_defaults(function=serve_command)

    audit = subparsers.add_parser("audit")
    audit.add_argument("--data", required=True)
    audit.add_argument("--submission", required=True)
    audit.add_argument("--output", required=True)
    audit.add_argument("--expected-count", type=int)
    audit.set_defaults(function=audit_command)

    finalize = subparsers.add_parser("finalize")
    add_manifest_device(finalize)
    finalize.add_argument("--data", default="/content/glim_j_validation.jsonl")
    finalize.add_argument(
        "--output-dir",
        default="/content/drive/MyDrive/GLIM_J_COMP/GLIM_J_FINAL",
    )
    finalize.add_argument("--batch-size", type=int)
    finalize.add_argument("--expected-count", type=int, default=400)
    finalize.add_argument("--determinism-examples", type=int, default=16)
    finalize.add_argument("--sequential-examples", type=int, default=8)
    finalize.set_defaults(function=finalize_command)

    self_test = subparsers.add_parser("self-test")
    self_test.add_argument("--temp-dir", default="output/glim_j_10_self_test")
    self_test.set_defaults(function=self_test_command)

    pipeline = subparsers.add_parser("pipeline")
    pipeline.add_argument("--script-dir", default="/content")
    pipeline.add_argument("--data", default="/content/glim_j_validation.jsonl")
    pipeline.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    pipeline.add_argument("--expected-count", type=int, default=400)
    pipeline.add_argument("--determinism-examples", type=int, default=16)
    pipeline.add_argument("--force-supervised", action="store_true")
    pipeline.add_argument("--dry-run", action="store_true")
    pipeline.set_defaults(function=pipeline_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
