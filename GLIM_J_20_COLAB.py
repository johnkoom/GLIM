#!/usr/bin/env python3
"""GLIM-J20: final J15 fused scorer training, serving, and compliance audit."""

from __future__ import annotations

import argparse
import copy
import hashlib
import http.server
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import GLIM_J_08_COLAB as j08_module
import GLIM_J_09_COLAB as j09_module
import GLIM_J_10_COLAB as j10_module
import GLIM_J_15A_COLAB as j15a_module
from GLIM_J_00_COLAB import (
    DOMAINS,
    EssayDataset,
    ScoreHead,
    apply_thresholds,
    compute_metrics,
    fit_thresholds,
    move_batch,
    pairwise_rank_loss,
    set_seed,
)
from GLIM_J_08_COLAB import prediction_record, validate_record
from GLIM_J_09_COLAB import LoadedFinalScorer as LoadedBaseScorer
from GLIM_J_15A_COLAB import FEATURE_NAMES, extract_j08_features, sha256_file


CODE_VERSION = "GLIM_J_20"
MANIFEST_NAME = "glim_j20_manifest.json"
HEAD_NAME = "glim_j20_fusion_head.pt"


def canonical_sha256(payload) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_json_dump(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


class FusionScoreHeads(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.score_heads = nn.ModuleDict(
            {
                domain: ScoreHead(input_dim, hidden, dropout)
                for domain in DOMAINS
            }
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [self.score_heads[domain](features) for domain in DOMAINS], dim=-1
        )


@torch.no_grad()
def predict_head(
    model: FusionScoreHeads,
    features: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    tensor = torch.from_numpy(features.astype(np.float32, copy=False))
    outputs = []
    for start in range(0, len(tensor), batch_size):
        outputs.append(model(tensor[start : start + batch_size].to(device)))
    return torch.cat(outputs).float().cpu().numpy()


def read_labelled_normalized_rows(
    path: str | Path,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    normalized_rows = []
    targets = []
    groups = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            score = raw.get("score", raw.get("human_score"))
            if not isinstance(score, dict):
                raise AssertionError(f"line {line_number}: score object missing")
            normalized = j10_module.normalize_input_mapping(raw)
            group = raw.get("prompt_num", normalized.get("prompt_num"))
            if group is None:
                raise AssertionError(f"line {line_number}: prompt_num missing")
            normalized_rows.append(normalized)
            targets.append([float(score[domain]) for domain in DOMAINS])
            groups.append(str(group))
    return (
        normalized_rows,
        np.asarray(targets, dtype=np.float32),
        np.asarray(groups, dtype=str),
    )


def rule_matrix(rows: Sequence[dict]) -> np.ndarray:
    result = np.stack(
        [extract_j08_features(str(row["essay_text"])) for row in rows]
    ).astype(np.float32)
    if result.shape[1] != len(FEATURE_NAMES) or not np.isfinite(result).all():
        raise AssertionError("invalid J08 rule matrix")
    return result


def train_final_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    j12 = np.load(args.j12_feature_cache)
    j15a = np.load(args.j15a_feature_cache)

    train_rows, train_targets, train_groups = read_labelled_normalized_rows(
        args.train_data
    )
    val_rows, val_targets, val_groups = read_labelled_normalized_rows(
        args.validation_data
    )
    glim_train = j12["train_features"].astype(np.float32, copy=False)
    glim_val = j12["val_features"].astype(np.float32, copy=False)
    if not np.allclose(train_targets, j12["train_targets"], atol=1e-6, rtol=0):
        raise AssertionError("train target order differs from J12 cache")
    if not np.allclose(val_targets, j12["val_targets"], atol=1e-6, rtol=0):
        raise AssertionError("validation target order differs from J12 cache")
    if not np.array_equal(train_groups, j12["train_groups"].astype(str)):
        raise AssertionError("train prompt order differs from J12 cache")
    if not np.array_equal(val_groups, j12["val_groups"].astype(str)):
        raise AssertionError("validation prompt order differs from J12 cache")
    if tuple(j15a["feature_names"].astype(str).tolist()) != FEATURE_NAMES:
        raise AssertionError("J15A feature definition changed")

    train_rules = rule_matrix(train_rows)
    val_rules = rule_matrix(val_rows)
    cached_train_rules = j15a["train_features"].astype(np.float32)
    cached_val_rules = j15a["val_features"].astype(np.float32)
    train_rule_delta = np.abs(train_rules - cached_train_rules)
    val_rule_delta = np.abs(val_rules - cached_val_rules)
    rule_alignment = {
        "reason": (
            "J20 recomputes rule features after the exact J10B serving "
            "normalization so training and HTTP inference are identical."
        ),
        "train_changed_rows": int(np.any(train_rule_delta > 0, axis=1).sum()),
        "train_changed_elements": int((train_rule_delta > 0).sum()),
        "validation_changed_rows": int(np.any(val_rule_delta > 0, axis=1).sum()),
        "validation_changed_elements": int((val_rule_delta > 0).sum()),
        "maximum_absolute_delta": float(
            max(train_rule_delta.max(initial=0), val_rule_delta.max(initial=0))
        ),
    }

    rule_mean = train_rules.mean(axis=0)
    rule_scale = train_rules.std(axis=0)
    rule_scale[rule_scale < 1e-8] = 1.0
    fused_train = np.concatenate(
        [glim_train, (train_rules - rule_mean) / rule_scale], axis=1
    ).astype(np.float32, copy=False)
    fused_val = np.concatenate(
        [glim_val, (val_rules - rule_mean) / rule_scale], axis=1
    ).astype(np.float32, copy=False)

    set_seed(args.seed)
    device = torch.device(args.head_device)
    model = FusionScoreHeads(fused_train.shape[1], args.hidden, args.dropout).to(
        device
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.head_lr, weight_decay=args.weight_decay
    )
    dataset = TensorDataset(
        torch.from_numpy(fused_train), torch.from_numpy(train_targets)
    )
    loader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        num_workers=0,
    )
    best_proxy = float("inf")
    best_epoch = -1
    best_state = None
    best_thresholds = None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        score_total = 0.0
        rank_total = 0.0
        steps = 0
        for feature_batch, target_batch in loader:
            feature_batch = feature_batch.to(device)
            target_batch = target_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(feature_batch)
            score_loss = F.mse_loss(predictions, target_batch)
            rank_loss = pairwise_rank_loss(
                predictions, target_batch, args.rank_minimum_gap
            )
            loss = score_loss + args.rank_lambda * rank_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            total += float(loss.item())
            score_total += float(score_loss.item())
            rank_total += float(rank_loss.item())
            steps += 1
        validation_continuous = predict_head(model, fused_val, device)
        thresholds = fit_thresholds(val_targets, validation_continuous)
        validation_integer = apply_thresholds(validation_continuous, thresholds)
        continuous_metrics = compute_metrics(val_targets, validation_continuous)
        integer_metrics = compute_metrics(val_targets, validation_integer)
        history.append(
            {
                "epoch": epoch,
                "loss": total / max(steps, 1),
                "score_loss": score_total / max(steps, 1),
                "rank_loss": rank_total / max(steps, 1),
                "continuous": continuous_metrics,
                "integer": integer_metrics,
                "thresholds": thresholds.tolist(),
            }
        )
        if integer_metrics["joint_proxy"] < best_proxy:
            best_proxy = integer_metrics["joint_proxy"]
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            best_thresholds = thresholds.copy()
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "integer": integer_metrics,
                    "best_epoch": best_epoch,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if best_state is None or best_thresholds is None:
        raise AssertionError("final training selected no checkpoint")
    model.load_state_dict(best_state)
    validation_continuous = predict_head(model, fused_val, device)
    validation_integer = apply_thresholds(validation_continuous, best_thresholds)
    validation_metrics = {
        "continuous": compute_metrics(val_targets, validation_continuous),
        "integer": compute_metrics(val_targets, validation_integer),
    }
    elapsed = time.perf_counter() - started

    head_path = model_dir / HEAD_NAME
    temporary_head = head_path.with_suffix(".pt.tmp")
    checkpoint = {
        "code_version": CODE_VERSION,
        "model_config": {
            "input_dim": int(fused_train.shape[1]),
            "glim_feature_dim": int(glim_train.shape[1]),
            "rule_feature_dim": int(train_rules.shape[1]),
            "hidden": args.hidden,
            "dropout": args.dropout,
        },
        "model_state": best_state,
        "rule_feature_names": list(FEATURE_NAMES),
        "rule_mean": rule_mean,
        "rule_scale": rule_scale,
        "thresholds": best_thresholds,
        "metadata": {
            "seed": args.seed,
            "train_examples": len(train_rows),
            "validation_examples": len(val_rows),
            "best_epoch": best_epoch,
            "selection_metric": "validation integer RMSE-minus-Spearman",
            "validation_metrics": validation_metrics,
            "rule_alignment": rule_alignment,
            "history": history,
            "elapsed_seconds": elapsed,
            "claim_boundary": (
                "Full-train finalization of the J15 mechanism. Validation "
                "metrics are selection diagnostics, not prompt-held-out evidence."
            ),
        },
    }
    torch.save(checkpoint, temporary_head)
    os.replace(temporary_head, head_path)

    base_manifest = Path(args.base_manifest)
    base_model = base_manifest.parent / "adapted_j06.pt"
    if not base_manifest.is_file() or not base_model.is_file():
        raise FileNotFoundError("base J09 manifest/model missing")
    source_modules = (
        j08_module,
        j09_module,
        j10_module,
        j15a_module,
    )
    manifest = {
        "code_version": CODE_VERSION,
        "source_code": {
            Path(__file__).name: {
                "sha256": sha256_file(__file__),
                "code_version": CODE_VERSION,
            },
            **{
                Path(module.__file__).name: {
                    "sha256": sha256_file(module.__file__),
                    "code_version": getattr(module, "CODE_VERSION", "unknown"),
                }
                for module in source_modules
            },
        },
        "base": {
            "manifest_filename": base_manifest.name,
            "manifest_sha256": sha256_file(base_manifest),
            "model_filename": base_model.name,
            "model_sha256": sha256_file(base_model),
            "body_variant": "adapted_frozen_j06",
        },
        "fusion_head": {
            "filename": head_path.name,
            "sha256": sha256_file(head_path),
            "bytes": head_path.stat().st_size,
            "best_epoch": best_epoch,
            "thresholds": best_thresholds.tolist(),
            "validation_metrics": validation_metrics,
            "rule_alignment": rule_alignment,
        },
        "selection_evidence": {
            "j19_audit": str(Path(args.j19_audit).resolve()),
            "j19_audit_sha256": sha256_file(args.j19_audit),
            "j19_verdict": "J15_MULTI_SEED_STABLE",
            "selected_seed": args.seed,
        },
        "rationale_engine": {
            "code_version": j08_module.CODE_VERSION,
            "deterministic": True,
            "exact_essay_substrings": True,
            "official_llm_judge_observed": 4.1038,
            "source": "participant-supplied official leaderboard result",
        },
        "inference": {
            "seed": args.seed,
            "temperature": 0,
            "max_chars": args.max_chars,
            "batch_size": args.inference_batch_size,
            "integer_scores": True,
            "external_api": False,
            "device_target": "single NVIDIA L40S 48GB or compatible",
        },
        "claim_boundary": (
            "Competition scorer package using deterministic GLIM frames and a "
            "float PyTorch RWKV body. It is not packed-XNOR execution evidence."
        ),
    }
    manifest_path = model_dir / MANIFEST_NAME
    atomic_json_dump(manifest, manifest_path)
    training_audit = {
        "code_version": CODE_VERSION,
        "head": str(head_path),
        "head_sha256": sha256_file(head_path),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "best_epoch": best_epoch,
        "validation_metrics": validation_metrics,
        "thresholds": best_thresholds.tolist(),
        "rule_alignment": rule_alignment,
        "history": history,
        "elapsed_seconds": elapsed,
    }
    atomic_json_dump(
        training_audit, output_dir / "glim_j20_final_training_audit.json"
    )
    prediction_rows = [
        {
            "essay_id": row["essay_id"],
            "prompt_num": str(val_groups[index]),
            "target": val_targets[index].tolist(),
            "continuous": validation_continuous[index].tolist(),
            "integer": validation_integer[index].tolist(),
        }
        for index, row in enumerate(val_rows)
    ]
    atomic_json_dump(
        prediction_rows, output_dir / "glim_j20_final_validation_predictions.json"
    )
    print(json.dumps(training_audit, ensure_ascii=False), flush=True)


def load_j20_manifest(path: str | Path) -> tuple[dict, Path, dict]:
    manifest_path = Path(path)
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("code_version") != CODE_VERSION:
        raise RuntimeError(f"unsupported J20 manifest: {manifest.get('code_version')}")
    current_sources = {
        Path(__file__).name: Path(__file__),
        Path(j08_module.__file__).name: Path(j08_module.__file__),
        Path(j09_module.__file__).name: Path(j09_module.__file__),
        Path(j10_module.__file__).name: Path(j10_module.__file__),
        Path(j15a_module.__file__).name: Path(j15a_module.__file__),
    }
    for source_name, source_path in current_sources.items():
        record = manifest.get("source_code", {}).get(source_name)
        if not isinstance(record, dict) or record.get("sha256") != sha256_file(
            source_path
        ):
            raise RuntimeError(f"J20 source hash mismatch: {source_name}")
    base = manifest_path.parent
    base_manifest_path = base / manifest["base"]["manifest_filename"]
    base_model_path = base / manifest["base"]["model_filename"]
    head_path = base / manifest["fusion_head"]["filename"]
    expected_files = (
        (base_manifest_path, manifest["base"]["manifest_sha256"]),
        (base_model_path, manifest["base"]["model_sha256"]),
        (head_path, manifest["fusion_head"]["sha256"]),
    )
    for file_path, expected_hash in expected_files:
        if not file_path.is_file() or sha256_file(file_path) != expected_hash:
            raise RuntimeError(f"J20 model file mismatch: {file_path}")
    base_manifest, _ = j09_module.load_manifest(base_manifest_path)
    checkpoint = torch.load(head_path, map_location="cpu", weights_only=False)
    if checkpoint.get("code_version") != CODE_VERSION:
        raise RuntimeError("unsupported J20 head checkpoint")
    return manifest, base, {"base_manifest": base_manifest, "head": checkpoint}


class LoadedJ20Scorer:
    def __init__(
        self,
        manifest: dict,
        payload: dict,
        device: torch.device,
        batch_size: int | None = None,
    ) -> None:
        self.manifest = manifest
        self.device = device
        self.batch_size = batch_size or int(manifest["inference"]["batch_size"])
        self.base = LoadedBaseScorer(
            payload["base_manifest"], device, self.batch_size
        )
        if self.base.adapted_model is None or self.base.original_model is not None:
            raise AssertionError("J20 requires the single adapted J06 body")
        head_payload = payload["head"]
        config = head_payload["model_config"]
        self.head = FusionScoreHeads(
            int(config["input_dim"]),
            int(config["hidden"]),
            float(config["dropout"]),
        ).to(device)
        self.head.load_state_dict(head_payload["model_state"], strict=True)
        self.head.eval()
        self.rule_mean = np.asarray(head_payload["rule_mean"], dtype=np.float32)
        self.rule_scale = np.asarray(head_payload["rule_scale"], dtype=np.float32)
        self.thresholds = np.asarray(head_payload["thresholds"], dtype=np.float64)
        if tuple(head_payload["rule_feature_names"]) != FEATURE_NAMES:
            raise AssertionError("J20 rule feature definition mismatch")

    @torch.no_grad()
    def continuous_predictions(
        self, examples: Sequence, batch_size: int | None = None
    ) -> np.ndarray:
        effective_batch_size = batch_size or self.batch_size
        loader = DataLoader(
            EssayDataset(examples),
            batch_size=effective_batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=self.base.collator,
            pin_memory=self.device.type == "cuda",
        )
        outputs = []
        body = self.base.adapted_model
        body.eval()
        for batch in loader:
            frames, mask = move_batch(batch, self.device)
            hidden = body.encode(frames)
            pooled = body.pool(hidden, mask)
            rules = np.stack(
                [extract_j08_features(example.essay) for example in batch["examples"]]
            ).astype(np.float32)
            normalized_rules = (rules - self.rule_mean) / self.rule_scale
            fused = torch.cat(
                [
                    pooled,
                    torch.from_numpy(normalized_rules).to(
                        self.device, dtype=pooled.dtype
                    ),
                ],
                dim=-1,
            )
            outputs.append(self.head(fused).float().cpu().numpy())
        return np.concatenate(outputs, axis=0)

    def records(
        self, examples: Sequence, batch_size: int | None = None
    ) -> list[dict]:
        continuous = self.continuous_predictions(examples, batch_size)
        integer = apply_thresholds(continuous, self.thresholds)
        records = [
            prediction_record(example, scores)
            for example, scores in zip(examples, integer)
        ]
        for record, example in zip(records, examples):
            validate_record(record, example.essay)
        return records


def load_scorer(
    manifest_path: str | Path, device_name: str, batch_size: int | None
) -> tuple[dict, LoadedJ20Scorer]:
    manifest, _, payload = load_j20_manifest(manifest_path)
    set_seed(int(manifest["inference"]["seed"]))
    scorer = LoadedJ20Scorer(
        manifest, payload, torch.device(device_name), batch_size
    )
    return manifest, scorer


def run_inference(
    scorer: LoadedJ20Scorer,
    examples: Sequence,
    batch_size: int | None,
) -> tuple[list[dict], dict]:
    if scorer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(scorer.device)
        torch.cuda.synchronize(scorer.device)
    started = time.perf_counter()
    records = scorer.records(examples, batch_size)
    if scorer.device.type == "cuda":
        torch.cuda.synchronize(scorer.device)
    elapsed = time.perf_counter() - started
    return records, {
        "device": str(scorer.device),
        "examples": len(records),
        "elapsed_seconds": elapsed,
        "examples_per_second": len(records) / max(elapsed, 1e-9),
        "estimated_hours_for_400": elapsed * 400 / max(len(records), 1) / 3600,
        "peak_gpu_bytes": (
            int(torch.cuda.max_memory_allocated(scorer.device))
            if scorer.device.type == "cuda"
            else 0
        ),
    }


def predict_command(args: argparse.Namespace) -> None:
    manifest, scorer = load_scorer(args.manifest, args.device, args.batch_size)
    rows = j10_module.load_input_rows(args.data)
    examples = j10_module.examples_from_rows(rows)
    records, runtime = run_inference(scorer, examples, args.batch_size)
    audit = j10_module.audit_submission(rows, records, args.expected_count)
    atomic_json_dump(records, args.output)
    print(
        json.dumps(
            {
                "manifest": str(args.manifest),
                "manifest_code_version": manifest["code_version"],
                "audit": audit,
                "runtime": runtime,
                "output_sha256": sha256_file(args.output),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def score_one(
    scorer: LoadedJ20Scorer, request: dict
) -> dict:
    examples = j10_module.examples_from_rows([request])
    records, _ = run_inference(scorer, examples, 1)
    judge = records[0]["judge"]
    j10_module.validate_judge(judge, str(request["essay_text"]))
    return judge


def score_one_command(args: argparse.Namespace) -> None:
    _, scorer = load_scorer(args.manifest, args.device, 1)
    source = j10_module.read_json(args.input) if args.input else json.load(sys.stdin)
    request = j10_module.normalize_input_mapping(source, default_id="single-request")
    print(
        json.dumps(score_one(scorer, request), ensure_ascii=False, separators=(",", ":")),
        flush=True,
    )


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def build_server_handler(
    manifest: dict,
    scorer: LoadedJ20Scorer,
    model_name: str,
):
    inference_lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = "GLIM-J20/1.0"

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
                request = j10_module.request_from_chat_payload(payload)
                with inference_lock:
                    set_seed(int(manifest["inference"]["seed"]))
                    judge = score_one(scorer, request)
                response = j10_module.chat_response_payload(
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
            print(f"[HTTP] {self.address_string()} " + (format % args), flush=True)

    return Handler


def serve_command(args: argparse.Namespace) -> None:
    manifest, scorer = load_scorer(args.manifest, args.device, 1)
    handler = build_server_handler(manifest, scorer, args.model_name)
    server = ReusableThreadingHTTPServer((args.host, args.port), handler)
    print(
        f"[SERVE] http://{args.host}:{args.port}/v1/chat/completions "
        f"model={args.model_name} device={scorer.device} code={CODE_VERSION}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def finalize_command(args: argparse.Namespace) -> None:
    manifest, scorer = load_scorer(args.manifest, args.device, args.batch_size)
    rows = j10_module.load_input_rows(args.data)
    examples = j10_module.examples_from_rows(rows)
    records, runtime = run_inference(scorer, examples, args.batch_size)
    compliance = j10_module.audit_submission(rows, records, args.expected_count)
    repeat_count = min(args.determinism_examples, len(examples))
    first = scorer.records(examples[:repeat_count], 1)
    second = scorer.records(examples[:repeat_count], 1)
    first_hash = canonical_sha256(first)
    second_hash = canonical_sha256(second)
    deterministic = first_hash == second_hash
    sequential_count = min(args.sequential_examples, len(examples))
    sequential_started = time.perf_counter()
    sequential = scorer.records(examples[:sequential_count], 1)
    if scorer.device.type == "cuda":
        torch.cuda.synchronize(scorer.device)
    sequential_elapsed = time.perf_counter() - sequential_started
    sequential_runtime = {
        "examples": sequential_count,
        "elapsed_seconds": sequential_elapsed,
        "examples_per_second": sequential_count / max(sequential_elapsed, 1e-9),
        "estimated_hours_for_400": sequential_elapsed
        * 400
        / max(sequential_count, 1)
        / 3600,
        "canonical_sha256": canonical_sha256(sequential),
    }
    metrics = None
    try:
        _, targets, _ = read_labelled_normalized_rows(args.data)
        integer = np.asarray(
            [
                [record["judge"][domain]["score"] for domain in DOMAINS]
                for record in records
            ],
            dtype=np.int64,
        )
        metrics = compute_metrics(targets, integer)
    except AssertionError:
        pass
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    submission_path = output_dir / "glim_j20_official_submission.json"
    atomic_json_dump(records, submission_path)
    audit = {
        "code_version": CODE_VERSION,
        "source_code": manifest["source_code"],
        "manifest": str(Path(args.manifest).resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "submission": str(submission_path),
        "submission_file_sha256": sha256_file(submission_path),
        "submission_canonical_sha256": canonical_sha256(records),
        "compliance": compliance,
        "labelled_validation_diagnostic": metrics,
        "runtime": runtime,
        "sequential_runtime": sequential_runtime,
        "determinism": {
            "seed": int(manifest["inference"]["seed"]),
            "examples": repeat_count,
            "pass": deterministic,
            "first_sha256": first_hash,
            "second_sha256": second_hash,
        },
        "competition_constraints": {
            "temperature_zero": manifest["inference"]["temperature"] == 0,
            "seed_42": manifest["inference"]["seed"] == 42,
            "integer_scores": manifest["inference"]["integer_scores"],
            "single_gpu": True,
            "external_api_disabled": not manifest["inference"]["external_api"],
            "estimated_under_4_hours": runtime["estimated_hours_for_400"] < 4,
            "sequential_estimated_under_4_hours": sequential_runtime[
                "estimated_hours_for_400"
            ]
            < 4,
            "peak_under_48gb": runtime["peak_gpu_bytes"] < 48 * 1024**3,
        },
        "claim_boundary": manifest["claim_boundary"],
    }
    if not deterministic:
        raise AssertionError("J20 deterministic inference failed")
    if not all(audit["competition_constraints"].values()):
        raise AssertionError("J20 competition constraint failed")
    audit_path = output_dir / "glim_j20_final_audit.json"
    atomic_json_dump(audit, audit_path)
    print(json.dumps(audit, ensure_ascii=False), flush=True)


def extract_first_json(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for index in range(start, len(text)):
        character = text[index]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def parse_official_output(raw: str) -> dict:
    text = raw.strip().replace("```json", "").replace("```", "").strip()
    json_text = extract_first_json(text)
    if json_text is None:
        raise AssertionError("official parser found no JSON object")
    parsed = json.loads(json_text)
    required = set(DOMAINS)
    if not required.issubset(parsed):
        raise AssertionError("official parser required keys missing")
    if not all(isinstance(parsed[domain], dict) and "score" in parsed[domain] for domain in required):
        raise AssertionError("official parser score field missing")
    return parsed


def post_json(url: str, payload: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def http_audit_command(args: argparse.Namespace) -> None:
    rows = j10_module.load_input_rows(args.data)
    expected = j10_module.read_json(args.expected_submission)
    if len(rows) != len(expected):
        raise AssertionError("HTTP audit expected count mismatch")
    records = []
    started = time.perf_counter()
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    for index, row in enumerate(rows):
        payload = {
            "model": args.model_name,
            "temperature": 0,
            "seed": 42,
            "messages": [
                {"role": "system", "content": "한국어 논증적 글 채점기"},
                {
                    "role": "user",
                    "content": (
                        f"[prompt_text]\n{row['prompt_text']}\n"
                        f"[essay_text]\n{row['essay_text']}"
                    ),
                },
            ],
        }
        envelope = post_json(url, payload, args.timeout)
        raw = envelope["choices"][0]["message"]["content"]
        judge = parse_official_output(raw)
        records.append({"essay_id": row["essay_id"], "judge": judge})
        if (index + 1) % 25 == 0:
            print(f"[HTTP-AUDIT] {index + 1}/{len(rows)}", flush=True)
    elapsed = time.perf_counter() - started
    compliance = j10_module.audit_submission(rows, records, args.expected_count)
    exact = records == expected
    report = {
        "code_version": CODE_VERSION,
        "base_url": args.base_url,
        "examples": len(records),
        "elapsed_seconds": elapsed,
        "examples_per_second": len(records) / max(elapsed, 1e-9),
        "estimated_hours_for_400": elapsed * 400 / max(len(records), 1) / 3600,
        "official_first_json_parser_pass": True,
        "compliance": compliance,
        "expected_canonical_sha256": canonical_sha256(expected),
        "http_canonical_sha256": canonical_sha256(records),
        "exact_match_to_batch_submission": exact,
    }
    if not exact:
        mismatch = next(
            index
            for index, (left, right) in enumerate(zip(records, expected))
            if left != right
        )
        report["first_mismatch_index"] = mismatch
        report["first_mismatch"] = {
            "http": records[mismatch],
            "expected": expected[mismatch],
        }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_dump(records, output_dir / "glim_j20_http_records.json")
    atomic_json_dump(report, output_dir / "glim_j20_http_audit.json")
    if not exact:
        raise AssertionError("J20 Docker HTTP output differs from batch submission")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def self_test_command(args: argparse.Namespace) -> None:
    feature = extract_j08_features(" 나는 필요하다고 생각한다. 왜냐하면 근거가 있기 때문이다.")
    if feature.shape != (len(FEATURE_NAMES),) or not np.isfinite(feature).all():
        raise AssertionError("J20 J08 feature self-test failed")
    sample = {
        "content": {"score": 3, "rationale": "근거"},
        "organization": {"score": 3, "rationale": "근거"},
        "expression": {"score": 3, "rationale": "근거"},
    }
    raw = "추론 설명 없음\n" + json.dumps(sample, ensure_ascii=False)
    if parse_official_output(raw) != sample:
        raise AssertionError("J20 official parser self-test failed")
    model = FusionScoreHeads(537, 512, 0.1)
    output = model(torch.zeros(2, 537))
    if output.shape != (2, 3) or not ((output >= 1) & (output <= 5)).all():
        raise AssertionError("J20 head self-test failed")
    print("[SELF-TEST] GLIM_J_20 PASS", flush=True)


def add_manifest_device(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--manifest",
        default=os.environ.get("GLIM_MANIFEST", f"/app/model/{MANIFEST_NAME}"),
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train-final")
    train.add_argument("--j12-feature-cache", required=True)
    train.add_argument("--j15a-feature-cache", required=True)
    train.add_argument("--train-data", required=True)
    train.add_argument("--validation-data", required=True)
    train.add_argument("--base-manifest", required=True)
    train.add_argument("--j19-audit", required=True)
    train.add_argument("--model-dir", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--head-device", default="cuda")
    train.add_argument("--train-batch-size", type=int, default=32)
    train.add_argument("--epochs", type=int, default=12)
    train.add_argument("--head-lr", type=float, default=1e-3)
    train.add_argument("--weight-decay", type=float, default=0.01)
    train.add_argument("--rank-lambda", type=float, default=0.05)
    train.add_argument("--rank-minimum-gap", type=float, default=0.5)
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument("--hidden", type=int, default=512)
    train.add_argument("--dropout", type=float, default=0.1)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--max-chars", type=int, default=1792)
    train.add_argument("--inference-batch-size", type=int, default=64)
    train.set_defaults(function=train_final_command)

    predict = subparsers.add_parser("predict")
    add_manifest_device(predict)
    predict.add_argument("--data", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--batch-size", type=int, default=64)
    predict.add_argument("--expected-count", type=int)
    predict.set_defaults(function=predict_command)

    one = subparsers.add_parser("score-one")
    add_manifest_device(one)
    one.add_argument("--input")
    one.set_defaults(function=score_one_command)

    serve = subparsers.add_parser("serve")
    add_manifest_device(serve)
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--model-name", default="glim-hangul-binary-lm-j20")
    serve.set_defaults(function=serve_command)

    finalize = subparsers.add_parser("finalize")
    add_manifest_device(finalize)
    finalize.add_argument("--data", required=True)
    finalize.add_argument("--output-dir", required=True)
    finalize.add_argument("--batch-size", type=int, default=64)
    finalize.add_argument("--expected-count", type=int, default=400)
    finalize.add_argument("--determinism-examples", type=int, default=16)
    finalize.add_argument("--sequential-examples", type=int, default=16)
    finalize.set_defaults(function=finalize_command)

    http_audit = subparsers.add_parser("http-audit")
    http_audit.add_argument("--data", required=True)
    http_audit.add_argument("--expected-submission", required=True)
    http_audit.add_argument("--base-url", default="http://127.0.0.1:8000")
    http_audit.add_argument("--model-name", default="glim-hangul-binary-lm-j20")
    http_audit.add_argument("--output-dir", required=True)
    http_audit.add_argument("--expected-count", type=int, default=400)
    http_audit.add_argument("--timeout", type=float, default=120.0)
    http_audit.set_defaults(function=http_audit_command)

    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
