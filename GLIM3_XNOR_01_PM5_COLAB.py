#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-run Colab audit for the GLIM3_XNOR_01 PM5 CUDA PTX engine.

This is an inference-speed and exactness experiment.  It does not train the
model and cannot change the official learning, inference, or output scores.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parent
PTX_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CUDA_PTX_CORE_COLAB.py"
F32F_PATH = ROOT / "GLIM3_XNOR_01_F32_FUSED_RECURRENT.py"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
G409_PATH = ROOT / "GLIM3_409A_ROWQ3_XNOR_OUTPUT_INDEPENDENT.py"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
OX3_PATH = ROOT / "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_PROBE.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
OUTPUT = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm5_colab_results.json"

CODE_VERSION = "GLIM3_XNOR_01_PM5_COLAB_V1"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
EXPECTED_ARTIFACT = "bf40533f76cd7fc24e3e48ac1fce07468572ba5001f87ccb6efb0695b0290f1a"
PROMPT = "것이 무역이다. 그러나 저들에"
PROMPT_LENGTH = 16
STEPS = 32
DEFAULT_PAIRS = 10
CPU_THREADS = 8


class ColabProbeError(RuntimeError):
    pass


def import_file(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def required_files() -> list[Path]:
    return [
        PTX_PATH,
        ROOT / "GLIM3_XNOR_01_PACKED_CUDA_PTX_CORE.py",
        ROOT / "GLIM3_XNOR_01_PACKED_CORE_V7.py",
        ROOT / "GLIM3_XNOR_01_PACKED_CORE_V2.py",
        ROOT / "GLIM3_XNOR_01_PACKED_CORE.py",
        ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py",
        F32F_PATH,
        G408_PATH,
        G409_PATH,
        OX1_PATH,
        OX3_PATH,
        CHECKPOINT,
        ARTIFACT,
    ]


def preflight() -> None:
    missing = [str(path) for path in required_files() if not path.is_file()]
    if missing:
        raise ColabProbeError("missing PM5 bundle files: " + ", ".join(missing))
    if len(PROMPT) != PROMPT_LENGTH:
        raise ColabProbeError("registered prompt length changed")
    if not torch.cuda.is_available():
        raise ColabProbeError(
            "GPU가 꺼져 있어. 코랩 메뉴에서 런타임 > 런타임 유형 변경 > GPU를 골라줘."
        )
    checkpoint_hash = sha256_file(CHECKPOINT)
    artifact_hash = sha256_file(ARTIFACT)
    if checkpoint_hash != EXPECTED_CHECKPOINT:
        raise ColabProbeError(f"checkpoint hash mismatch: {checkpoint_hash}")
    if artifact_hash != EXPECTED_ARTIFACT:
        raise ColabProbeError(f"PM4 artifact hash mismatch: {artifact_hash}")


def run(pairs: int = DEFAULT_PAIRS) -> dict[str, Any]:
    started = time.perf_counter()
    if pairs < 4:
        raise ColabProbeError("pairs must be at least 4")
    preflight()
    torch.set_num_threads(min(CPU_THREADS, os.cpu_count() or CPU_THREADS))

    ptx = import_file(PTX_PATH, "pm5_colab_ptx")
    f32f = import_file(F32F_PATH, "pm5_colab_f32f")
    g408 = import_file(G408_PATH, "pm5_colab_g408")
    g409 = import_file(G409_PATH, "pm5_colab_g409")
    ox1 = import_file(OX1_PATH, "pm5_colab_ox1")
    ox3 = import_file(OX3_PATH, "pm5_colab_ox3_helpers")

    ptx.BASE.GLIM = ptx.BASE.import_source()
    f32f.BASE = ptx.BASE
    artifact = torch.load(ARTIFACT, map_location="cpu", weights_only=False)

    cpu_model, checkpoint, char2idx = ptx.BASE.load_model(ptx.BASE.Deadline())
    cpu_model.eval()
    ptx.BASE.packed_xnor_linear = ptx.V7.packed_xnor_linear_v7
    cpu_patched = ptx.BASE.patch_model(cpu_model)
    cpu_fused = f32f.patch_steps(cpu_model)

    dense_probe = ptx.BASE.GLIM.DetachedSemanticProbe(
        cpu_model.dim, len(char2idx)
    ).eval()
    dense_probe.load_state_dict(artifact["main_probe_state"], strict=True)
    compiled = g408.compile_head(dense_probe)
    cpu_readout_exact = g409.RowQ3Readout(compiled, ox1, packed=True)
    cpu_readout_perf = g409.RowQ3Readout(compiled, ox1, packed=True)

    unknown = sum(character not in char2idx for character in PROMPT)
    prompt_ids = [char2idx.get(character, 0) for character in PROMPT]

    ptx_model, checkpoint_gpu, char2idx_gpu = ptx.BASE.load_model(ptx.BASE.Deadline())
    ptx_model = ptx_model.cuda().eval()
    ptx_patched = ptx.patch_model(ptx_model)
    ptx_fused = ptx.patch_recurrent_steps(ptx_model)

    float_model, _, _ = ptx.BASE.load_model(ptx.BASE.Deadline())
    float_model = float_model.cuda().eval()

    cpu_modules = [
        module
        for module in cpu_model.modules()
        if isinstance(module, ptx.BASE.GLIM.BitSliceLinear)
    ]
    ptx_modules = [
        module
        for module in ptx_model.modules()
        if isinstance(module, ptx.BASE.GLIM.BitSliceLinear)
    ]
    module_mismatches = 0
    module_values = 0
    with torch.inference_mode():
        for index, (left, right) in enumerate(zip(cpu_modules, ptx_modules)):
            width = left.in_features
            lane = torch.arange(width, dtype=torch.int64)
            q3 = torch.stack(
                (
                    ((lane + index * 7) % 64) - 32,
                    torch.where((lane & 1) == 0, torch.tensor(-32), torch.tensor(31)),
                    torch.zeros(width, dtype=torch.int64),
                )
            ).to(torch.float32) / 8.0
            expected = left(q3)
            actual = right(q3.cuda()).cpu()
            module_mismatches += int(torch.count_nonzero(expected != actual).item())
            module_values += int(expected.numel())

    edge_q3 = torch.stack(
        (
            torch.full((cpu_model.dim,), -32, dtype=torch.int64),
            torch.full((cpu_model.dim,), 31, dtype=torch.int64),
            (torch.arange(cpu_model.dim, dtype=torch.int64) % 64) - 32,
            31 - (torch.arange(cpu_model.dim, dtype=torch.int64) % 64),
            torch.zeros(cpu_model.dim, dtype=torch.int64),
        )
    ).to(torch.float32) / 8.0
    edge_cpu = torch.stack(
        [cpu_readout_exact.score(row.reshape(1, -1)) for row in edge_q3]
    )
    packed_head = ptx.pack_q3_prototypes_cuda(
        compiled["weight_q3"],
        compiled["scale_q30"],
        compiled["bias_q30"],
        torch.device("cuda"),
    )
    with torch.inference_mode():
        edge_valid = ptx.packed_q3_logits_cuda(edge_q3.cuda(), packed_head)
        edge_gpu = torch.cat(
            (torch.full((edge_valid.shape[0], 1), -1e4, device="cuda"), edge_valid),
            dim=1,
        ).cpu()
    edge_mismatches = int(torch.count_nonzero(edge_cpu != edge_gpu).item())

    trace_runner = ox3.CudaGraphRunner(
        "ptx", ptx_model, ptx, compiled, prompt_ids, STEPS, trace=True
    )
    trace_runner.replay()
    gpu_trace = trace_runner.snapshot()
    cpu_trace = ox3.generate_cpu(
        cpu_model, prompt_ids, cpu_readout_exact, STEPS, trace=True
    )
    trace_exact, trace_audit = ox3.exact_trace(cpu_trace, gpu_trace)
    expected_ids = cpu_trace["generated_ids"]

    ptx_runner = ox3.CudaGraphRunner(
        "ptx", ptx_model, ptx, compiled, prompt_ids, STEPS, trace=False
    )
    float_runner = ox3.CudaGraphRunner(
        "float", float_model, ptx, compiled, prompt_ids, STEPS, trace=False
    )
    cpu_warm = ox3.generate_cpu(
        cpu_model, prompt_ids, cpu_readout_perf, STEPS, trace=False
    )
    for _ in range(3):
        ptx_runner.replay()
        float_runner.replay()
    torch.cuda.synchronize()

    order_cycle = (
        ("cpu", "ptx", "float"),
        ("float", "ptx", "cpu"),
        ("ptx", "cpu", "float"),
        ("float", "cpu", "ptx"),
        ("cpu", "float", "ptx"),
        ("ptx", "float", "cpu"),
    )
    rounds: list[dict[str, Any]] = []
    for pair_index in range(pairs):
        order = order_cycle[pair_index % len(order_cycle)]
        timings: dict[str, float] = {}
        ids: dict[str, list[int]] = {}
        for label in order:
            torch.cuda.synchronize()
            tick = time.perf_counter()
            if label == "cpu":
                output = ox3.generate_cpu(
                    cpu_model, prompt_ids, cpu_readout_perf, STEPS, trace=False
                )
                ids[label] = output["generated_ids"]
            elif label == "ptx":
                ptx_runner.replay()
            else:
                float_runner.replay()
            torch.cuda.synchronize()
            timings[label] = time.perf_counter() - tick
            if label == "ptx":
                ids[label] = ptx_runner.generated_ids.cpu().tolist()
            elif label == "float":
                ids[label] = float_runner.generated_ids.cpu().tolist()
        rounds.append(
            {
                "order": list(order),
                "cpu_seconds": timings["cpu"],
                "ptx_seconds": timings["ptx"],
                "float_seconds": timings["float"],
                "cpu_over_ptx": timings["cpu"] / timings["ptx"],
                "float_over_ptx": timings["float"] / timings["ptx"],
                "all_ids_exact": ids["cpu"] == ids["ptx"] == ids["float"] == expected_ids,
            }
        )

    cpu_times = [row["cpu_seconds"] for row in rounds]
    ptx_times = [row["ptx_seconds"] for row in rounds]
    float_times = [row["float_seconds"] for row in rounds]
    cpu_ratios = [row["cpu_over_ptx"] for row in rounds]
    float_ratios = [row["float_over_ptx"] for row in rounds]
    performance = {
        "cpu_median_seconds": statistics.median(cpu_times),
        "ptx_median_seconds": statistics.median(ptx_times),
        "float_median_seconds": statistics.median(float_times),
        "speedup_vs_colab_cpu": statistics.median(cpu_times) / statistics.median(ptx_times),
        "speedup_vs_same_gpu_float": statistics.median(float_times) / statistics.median(ptx_times),
        "pair_median_vs_colab_cpu": statistics.median(cpu_ratios),
        "pair_median_vs_same_gpu_float": statistics.median(float_ratios),
        "worst_pair_vs_colab_cpu": min(cpu_ratios),
        "worst_pair_vs_same_gpu_float": min(float_ratios),
        "wins_vs_colab_cpu": sum(value > 1.0 for value in cpu_ratios),
        "wins_vs_same_gpu_float": sum(value > 1.0 for value in float_ratios),
        "rounds": rounds,
    }
    elapsed = time.perf_counter() - started
    gates = {
        "registered_assets_exact": (
            sha256_file(CHECKPOINT) == EXPECTED_CHECKPOINT
            and sha256_file(ARTIFACT) == EXPECTED_ARTIFACT
        ),
        "checkpoint_and_topology_exact": (
            bool(checkpoint.get("complete"))
            and int(checkpoint.get("data_m", -1)) == 100
            and bool(checkpoint_gpu.get("complete"))
            and char2idx == char2idx_gpu
            and len(char2idx) == 2561
            and unknown == 0
            and cpu_patched == ptx_patched == len(cpu_modules) == len(ptx_modules) == 41
            and cpu_fused == ptx_fused == 6
        ),
        "actual_41_modules_exact": module_mismatches == 0 and module_values > 0,
        "full_vocabulary_edges_exact": edge_mismatches == 0,
        "full_trace_exact": trace_exact,
        "warm_and_timed_ids_exact": (
            cpu_warm["generated_ids"] == expected_ids
            and all(row["all_ids_exact"] for row in rounds)
        ),
        "same_gpu_speedup_ge_1_05": performance["speedup_vs_same_gpu_float"] >= 1.05,
        "same_gpu_pair_median_ge_1_05": performance["pair_median_vs_same_gpu_float"] >= 1.05,
        "same_gpu_wins_ge_80_percent": performance["wins_vs_same_gpu_float"] >= (pairs * 4 + 4) // 5,
        "same_gpu_worst_pair_ge_0_98": performance["worst_pair_vs_same_gpu_float"] >= 0.98,
        "budget_le_600_seconds": elapsed <= 600.0,
        "no_training_or_human_labels": True,
    }
    passed = all(gates.values())
    result = {
        "code_version": CODE_VERSION,
        "verdict": "GLIM3_XNOR_01_PM5_COLAB_PASS" if passed else "GLIM3_XNOR_01_PM5_COLAB_FAIL",
        "hardware": {
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "torch": torch.__version__,
            "ptx_adapter": ptx.runtime_contract(),
        },
        "configuration": {
            "prompt": PROMPT,
            "prompt_length": PROMPT_LENGTH,
            "generate_steps": STEPS,
            "pairs": pairs,
            "batch": 1,
            "training": False,
            "human_labels": False,
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "exactness": {
            "module_values": module_values,
            "module_mismatches": module_mismatches,
            "full_vocabulary_edge_values": int(edge_cpu.numel()),
            "full_vocabulary_edge_mismatches": edge_mismatches,
            "trace": trace_audit,
            "generated_ids": expected_ids,
        },
        "setup": {
            "trace_capture_seconds": trace_runner.capture_seconds,
            "ptx_capture_seconds": ptx_runner.capture_seconds,
            "float_capture_seconds": float_runner.capture_seconds,
            "capture_excluded_from_timing": True,
        },
        "performance": performance,
        "gates": gates,
        "asset_hashes": {
            "checkpoint": sha256_file(CHECKPOINT),
            "pm4_artifact": sha256_file(ARTIFACT),
            "colab_code": sha256_file(Path(__file__)),
            "colab_adapter": sha256_file(PTX_PATH),
            "registered_ptx_core": sha256_file(ROOT / "GLIM3_XNOR_01_PACKED_CUDA_PTX_CORE.py"),
        },
        "official_score_before": {"learning": 58, "inference": 66, "output": 38},
        "official_score_after": {"learning": 58, "inference": 66, "output": 38},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "claim_boundary": (
            "Colab GPU, fixed 16-character prompt plus 32 greedy steps, batch 1, "
            "steady state after one-time graph capture; no training or quality claim"
        ),
        "elapsed_seconds": elapsed,
    }
    atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=DEFAULT_PAIRS)
    args = parser.parse_args()
    result = run(args.pairs)
    speed = result["performance"]["speedup_vs_same_gpu_float"]
    if result["verdict"].endswith("PASS"):
        print("성공: XNOR 답이 모두 같았어.")
        print(f"같은 그래픽카드의 일반 계산보다 {speed:.3f}배 빨랐어.")
    else:
        print("시험은 끝났지만 통과하지 못했어. 자세한 숫자는 결과 파일에 저장했어.")
    print(f"결과 파일: {OUTPUT}")


if __name__ == "__main__":
    main()
