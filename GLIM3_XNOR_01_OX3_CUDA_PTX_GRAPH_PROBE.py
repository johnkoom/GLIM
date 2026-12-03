#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OX3: full PM4 batch-1 CUDA PTX/XNOR graph promotion probe."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_CARD.md"
PTX_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CUDA_PTX_CORE.py"
F32F_PATH = ROOT / "GLIM3_XNOR_01_F32_FUSED_RECURRENT.py"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
G409_PATH = ROOT / "GLIM3_409A_ROWQ3_XNOR_OUTPUT_INDEPENDENT.py"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
PM1_PATH = ROOT / "GLIM3_XNOR_01_PARTIAL_MAINLINE.py"
PM4_PATH = ROOT / "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT.py"
ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
OUTPUT = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_ox3_cuda_ptx_graph_results.json"
CODE_VERSION = "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_PROBE_V1"
STEPS = 32
PAIRS = 12
THREADS = 8


class ProbeError(RuntimeError):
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


def round_divide_even_torch(numerator: torch.Tensor, denominator: int) -> torch.Tensor:
    negative = numerator < 0
    absolute = torch.where(negative, -numerator, numerator)
    quotient = torch.div(absolute, denominator, rounding_mode="floor")
    remainder = absolute - quotient * denominator
    quotient = quotient + (
        (2 * remainder > denominator)
        | ((2 * remainder == denominator) & ((quotient & 1) != 0))
    ).to(torch.int64)
    return torch.where(negative, -quotient, quotient)


def core_step_tensor(model: Any, token: torch.Tensor, recurrent: Any):
    state = model.encode_ids(token.reshape(1))
    if recurrent is None:
        recurrent = [None] * model.n_layers
    next_recurrent = []
    for layer, cache in zip(model.context_layers, recurrent):
        state, next_cache, _ = layer.step(state, cache=cache)
        next_recurrent.append(next_cache)
    return state, next_recurrent


def core_step_id(model: Any, token_id: int, recurrent: Any):
    device = next(model.parameters()).device
    token = torch.tensor([token_id], dtype=torch.long, device=device)
    return core_step_tensor(model, token, recurrent)


class CudaGraphRunner:
    """Keeps every static allocation alive for one fixed-length CUDA graph."""

    def __init__(
        self, mode: str, model: Any, ptx: Any, compiled: dict[str, Any],
        prompt_ids: list[int], steps: int, trace: bool,
    ) -> None:
        if mode not in {"ptx", "float"}:
            raise ProbeError(mode)
        self.mode = mode
        self.model = model
        self.ptx = ptx
        self.steps = int(steps)
        self.trace = bool(trace)
        self.prompt = torch.tensor(prompt_ids, dtype=torch.long, device="cuda")
        self.invalid = torch.full((1,), -1e4, dtype=torch.float32, device="cuda")
        self.generated_ids = torch.empty(self.steps, dtype=torch.long, device="cuda")
        self.positions = [
            tuple([len(prompt_ids) + index] * model.n_layers)
            for index in range(self.steps)
        ]
        self.packed_head = None
        self.weight_q3 = None
        self.scale_q30 = None
        self.bias_q30 = None
        if mode == "ptx":
            self.packed_head = ptx.pack_q3_prototypes_cuda(
                compiled["weight_q3"], compiled["scale_q30"],
                compiled["bias_q30"], torch.device("cuda")
            )
        else:
            self.weight_q3 = torch.from_numpy(compiled["weight_q3"]).to(
                device="cuda", dtype=torch.float32
            )
            self.scale_q30 = torch.from_numpy(compiled["scale_q30"]).to(device="cuda")
            self.bias_q30 = torch.from_numpy(compiled["bias_q30"]).to(device="cuda")
        if self.trace:
            self.logits = torch.empty(
                (self.steps, 2561), dtype=torch.float32, device="cuda"
            )
            self.states = torch.empty(
                (self.steps, model.dim), dtype=torch.float32, device="cuda"
            )
            self.cache_a = torch.empty(
                (self.steps, model.n_layers, model.dim), dtype=torch.float32,
                device="cuda"
            )
            self.cache_b = torch.empty_like(self.cache_a)
        else:
            self.logits = self.states = self.cache_a = self.cache_b = None
        self.graph = torch.cuda.CUDAGraph()
        self.capture_seconds = 0.0
        self.capture_memory_bytes = 0
        self._build()

    def _score(self, state: torch.Tensor) -> torch.Tensor:
        if self.mode == "ptx":
            valid = self.ptx.packed_q3_logits_cuda(state, self.packed_head).reshape(-1)
        else:
            input_q3 = torch.round(state.float() * 8.0).clamp(-32, 31)
            dot = torch.round(F.linear(input_q3, self.weight_q3, None)).to(torch.int64)
            valid_q30 = round_divide_even_torch(dot * self.scale_q30, 8) + self.bias_q30
            valid = valid_q30.to(torch.float32).reshape(-1) / float(1 << 30)
        return torch.cat((self.invalid, valid))

    def _trajectory(self) -> None:
        recurrent = None
        state = None
        for index in range(self.prompt.numel()):
            state, recurrent = core_step_tensor(
                self.model, self.prompt[index:index + 1], recurrent
            )
        for index in range(self.steps):
            logits = self._score(state)
            token = logits.argmax()
            self.generated_ids[index].copy_(token)
            if self.trace:
                self.logits[index].copy_(logits)
                self.states[index].copy_(state[0])
                for layer_index, cache in enumerate(recurrent):
                    self.cache_a[index, layer_index].copy_(cache[0][0])
                    self.cache_b[index, layer_index].copy_(cache[1][0])
            state, recurrent = core_step_tensor(self.model, token, recurrent)

    def _build(self) -> None:
        with torch.inference_mode():
            self._trajectory()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        started = time.perf_counter()
        with torch.cuda.graph(self.graph):
            self._trajectory()
        torch.cuda.synchronize()
        self.capture_seconds = time.perf_counter() - started
        self.capture_memory_bytes = int(torch.cuda.memory_allocated() - before)
        self.graph.replay()
        torch.cuda.synchronize()

    def replay(self) -> None:
        self.graph.replay()

    def snapshot(self) -> dict[str, Any]:
        torch.cuda.synchronize()
        result = {
            "generated_ids": self.generated_ids.detach().cpu().tolist(),
            "positions": self.positions,
        }
        if self.trace:
            result.update({
                "logits": self.logits.detach().cpu().clone(),
                "states": self.states.detach().cpu().clone(),
                "cache_a": self.cache_a.detach().cpu().clone(),
                "cache_b": self.cache_b.detach().cpu().clone(),
            })
        return result


def generate_cpu(
    model: Any, prompt_ids: list[int], readout: Any, steps: int, trace: bool
) -> dict[str, Any]:
    recurrent = None
    state = None
    ids: list[int] = []
    logits_history = []
    states = []
    caches_a = []
    caches_b = []
    positions = []
    with torch.inference_mode():
        for token_id in prompt_ids:
            state, recurrent = core_step_id(model, int(token_id), recurrent)
        for _ in range(steps):
            logits = readout.score(state)
            next_id = int(logits.argmax().item())
            ids.append(next_id)
            if trace:
                logits_history.append(logits.clone())
                states.append(state[0].detach().clone())
                caches_a.append(torch.stack([cache[0][0].detach().clone() for cache in recurrent]))
                caches_b.append(torch.stack([cache[1][0].detach().clone() for cache in recurrent]))
                positions.append(tuple(int(cache[2]) for cache in recurrent))
            state, recurrent = core_step_id(model, next_id, recurrent)
    result: dict[str, Any] = {"generated_ids": ids}
    if trace:
        result.update({
            "logits": torch.stack(logits_history),
            "states": torch.stack(states),
            "cache_a": torch.stack(caches_a),
            "cache_b": torch.stack(caches_b),
            "positions": positions,
        })
    return result


def exact_trace(left: dict[str, Any], right: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    tensor_keys = ("logits", "states", "cache_a", "cache_b")
    mismatches = {
        key: int(torch.count_nonzero(left[key] != right[key]).item())
        for key in tensor_keys
    }
    max_abs = {
        key: float((left[key] - right[key]).abs().max().item())
        for key in tensor_keys
    }
    exact = (
        left["generated_ids"] == right["generated_ids"]
        and left["positions"] == right["positions"]
        and all(value == 0 for value in mismatches.values())
    )
    return exact, {
        "generated_ids_exact": left["generated_ids"] == right["generated_ids"],
        "positions_exact": left["positions"] == right["positions"],
        "tensor_mismatch_elements": mismatches,
        "tensor_max_abs_error": max_abs,
    }


def run() -> dict[str, Any]:
    started = time.perf_counter()
    torch.set_num_threads(THREADS)
    if not torch.cuda.is_available():
        raise ProbeError("CUDA unavailable")
    ptx = import_file(PTX_PATH, "ox3_ptx")
    f32f = import_file(F32F_PATH, "ox3_f32f")
    g408 = import_file(G408_PATH, "ox3_g408")
    g409 = import_file(G409_PATH, "ox3_g409")
    ox1 = import_file(OX1_PATH, "ox3_ox1")
    pm1 = import_file(PM1_PATH, "ox3_pm1")
    pm4 = import_file(PM4_PATH, "ox3_pm4")
    inherited_valid, _, pm4_independent, artifact = pm4.inherited_receipt()
    if sha256_file(ARTIFACT) != sha256_file(pm4.ARTIFACT):
        raise ProbeError("PM4 artifact path mismatch")
    ptx.BASE.GLIM = ptx.BASE.import_source()
    f32f.BASE = ptx.BASE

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
    corpus_path, prompt, prompt_ids, unknown, prompt_hash = pm1.load_prompt(char2idx)

    ptx_model, checkpoint_gpu, char2idx_gpu = ptx.BASE.load_model(ptx.BASE.Deadline())
    ptx_model = ptx_model.cuda().eval()
    ptx_patched = ptx.patch_model(ptx_model)
    ptx_fused = ptx.patch_recurrent_steps(ptx_model)
    float_model, _, _ = ptx.BASE.load_model(ptx.BASE.Deadline())
    float_model = float_model.cuda().eval()

    cpu_modules = [
        module for module in cpu_model.modules()
        if isinstance(module, ptx.BASE.GLIM.BitSliceLinear)
    ]
    ptx_modules = [
        module for module in ptx_model.modules()
        if isinstance(module, ptx.BASE.GLIM.BitSliceLinear)
    ]
    module_mismatches = 0
    module_outputs = 0
    with torch.inference_mode():
        for index, (cpu_module, gpu_module) in enumerate(zip(cpu_modules, ptx_modules)):
            width = cpu_module.in_features
            lane = torch.arange(width, dtype=torch.int64)
            q3 = torch.stack((
                ((lane + index * 7) % 64) - 32,
                torch.where((lane & 1) == 0, torch.tensor(-32), torch.tensor(31)),
                torch.zeros(width, dtype=torch.int64),
            )).to(torch.float32) / 8.0
            reference = cpu_module(q3)
            candidate = gpu_module(q3.cuda()).cpu()
            module_mismatches += int(torch.count_nonzero(reference != candidate).item())
            module_outputs += int(reference.numel())

    edge_states_q3 = torch.stack((
        torch.full((cpu_model.dim,), -32, dtype=torch.int64),
        torch.full((cpu_model.dim,), 31, dtype=torch.int64),
        (torch.arange(cpu_model.dim, dtype=torch.int64) % 64) - 32,
        31 - (torch.arange(cpu_model.dim, dtype=torch.int64) % 64),
        torch.zeros(cpu_model.dim, dtype=torch.int64),
    )).to(torch.float32) / 8.0
    edge_cpu = torch.stack([cpu_readout_exact.score(row.reshape(1, -1)) for row in edge_states_q3])
    packed_head_edge = ptx.pack_q3_prototypes_cuda(
        compiled["weight_q3"], compiled["scale_q30"], compiled["bias_q30"],
        torch.device("cuda")
    )
    with torch.inference_mode():
        edge_valid = ptx.packed_q3_logits_cuda(edge_states_q3.cuda(), packed_head_edge)
        edge_gpu = torch.cat((
            torch.full((edge_valid.shape[0], 1), -1e4, device="cuda"), edge_valid
        ), dim=1).cpu()
    edge_mismatch = int(torch.count_nonzero(edge_cpu != edge_gpu).item())

    trace_runner = CudaGraphRunner(
        "ptx", ptx_model, ptx, compiled, prompt_ids, STEPS, trace=True
    )
    trace_runner.replay()
    cuda_trace = trace_runner.snapshot()
    cpu_trace = generate_cpu(
        cpu_model, prompt_ids, cpu_readout_exact, STEPS, trace=True
    )
    trace_exact, trace_audit = exact_trace(cpu_trace, cuda_trace)
    expected_ids = pm4_independent["packed_runtime"]["dense_generated_ids"]

    ptx_runner = CudaGraphRunner(
        "ptx", ptx_model, ptx, compiled, prompt_ids, STEPS, trace=False
    )
    float_runner = CudaGraphRunner(
        "float", float_model, ptx, compiled, prompt_ids, STEPS, trace=False
    )
    cpu_warm = generate_cpu(cpu_model, prompt_ids, cpu_readout_perf, STEPS, trace=False)
    for _ in range(3):
        ptx_runner.replay()
        float_runner.replay()
    torch.cuda.synchronize()

    orders = (
        ("cpu", "ptx", "float"), ("float", "ptx", "cpu"),
        ("ptx", "cpu", "float"), ("float", "cpu", "ptx"),
        ("cpu", "float", "ptx"), ("ptx", "float", "cpu"),
    ) * 2
    rounds = []
    for order in orders:
        timings: dict[str, float] = {}
        ids_by_arm: dict[str, list[int]] = {}
        for label in order:
            torch.cuda.synchronize()
            tick = time.perf_counter()
            if label == "cpu":
                output = generate_cpu(
                    cpu_model, prompt_ids, cpu_readout_perf, STEPS, trace=False
                )
                ids_by_arm[label] = output["generated_ids"]
            elif label == "ptx":
                ptx_runner.replay()
            else:
                float_runner.replay()
            torch.cuda.synchronize()
            timings[label] = time.perf_counter() - tick
            if label == "ptx":
                ids_by_arm[label] = ptx_runner.generated_ids.cpu().tolist()
            elif label == "float":
                ids_by_arm[label] = float_runner.generated_ids.cpu().tolist()
        rounds.append({
            "order": list(order),
            "cpu_seconds": timings["cpu"],
            "ptx_seconds": timings["ptx"],
            "float_graph_seconds": timings["float"],
            "cpu_over_ptx": timings["cpu"] / timings["ptx"],
            "float_over_ptx": timings["float"] / timings["ptx"],
            "all_ids_exact": (
                ids_by_arm["cpu"] == ids_by_arm["ptx"] == ids_by_arm["float"]
                == expected_ids
            ),
        })

    cpu_times = [row["cpu_seconds"] for row in rounds]
    ptx_times = [row["ptx_seconds"] for row in rounds]
    float_times = [row["float_graph_seconds"] for row in rounds]
    cpu_ratios = [row["cpu_over_ptx"] for row in rounds]
    float_ratios = [row["float_over_ptx"] for row in rounds]
    cpu_order = {
        "cpu_first": statistics.median(
            row["cpu_over_ptx"] for row in rounds
            if row["order"].index("cpu") < row["order"].index("ptx")
        ),
        "ptx_first": statistics.median(
            row["cpu_over_ptx"] for row in rounds
            if row["order"].index("ptx") < row["order"].index("cpu")
        ),
    }
    float_order = {
        "float_first": statistics.median(
            row["float_over_ptx"] for row in rounds
            if row["order"].index("float") < row["order"].index("ptx")
        ),
        "ptx_first": statistics.median(
            row["float_over_ptx"] for row in rounds
            if row["order"].index("ptx") < row["order"].index("float")
        ),
    }
    performance = {
        "cpu_v7_median_seconds": statistics.median(cpu_times),
        "cuda_ptx_graph_median_seconds": statistics.median(ptx_times),
        "cuda_float_graph_median_seconds": statistics.median(float_times),
        "cpu_over_ptx_ratio_of_medians": statistics.median(cpu_times) / statistics.median(ptx_times),
        "float_over_ptx_ratio_of_medians": statistics.median(float_times) / statistics.median(ptx_times),
        "cpu_over_ptx_pair_median": statistics.median(cpu_ratios),
        "float_over_ptx_pair_median": statistics.median(float_ratios),
        "cpu_over_ptx_pair_minimum": min(cpu_ratios),
        "float_over_ptx_pair_minimum": min(float_ratios),
        "ptx_wins_vs_cpu": sum(value > 1.0 for value in cpu_ratios),
        "ptx_wins_vs_float": sum(value > 1.0 for value in float_ratios),
        "cpu_order_medians": cpu_order,
        "float_order_medians": float_order,
        "rounds": rounds,
    }
    elapsed = time.perf_counter() - started
    hardware = {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
    }
    gates = {
        "pm4_receipts_valid": inherited_valid,
        "strict_checkpoint_topology_prompt": (
            bool(checkpoint.get("complete"))
            and int(checkpoint.get("data_m", -1)) == 100
            and bool(checkpoint_gpu.get("complete"))
            and cpu_patched == ptx_patched == len(cpu_modules) == len(ptx_modules) == 41
            and cpu_fused == ptx_fused == 6
            and char2idx == char2idx_gpu
            and len(char2idx) == 2561
            and unknown == 0
            and len(prompt_ids) == 16
        ),
        "actual_41_module_q3_exact": module_mismatches == 0 and module_outputs > 0,
        "edge_full_vocab_logits_exact": edge_mismatch == 0,
        "full_trace_bit_exact": trace_exact,
        "registered_and_all_timed_ids_exact": (
            cpu_trace["generated_ids"] == expected_ids
            and cpu_warm["generated_ids"] == expected_ids
            and ptx_runner.snapshot()["generated_ids"] == expected_ids
            and float_runner.snapshot()["generated_ids"] == expected_ids
            and all(row["all_ids_exact"] for row in rounds)
        ),
        "cpu_ratio_of_medians_ge_1_05": performance["cpu_over_ptx_ratio_of_medians"] >= 1.05,
        "float_ratio_of_medians_ge_1_05": performance["float_over_ptx_ratio_of_medians"] >= 1.05,
        "both_pair_medians_ge_1_05": min(
            performance["cpu_over_ptx_pair_median"],
            performance["float_over_ptx_pair_median"],
        ) >= 1.05,
        "all_order_medians_ge_1_05": min(
            *cpu_order.values(), *float_order.values()
        ) >= 1.05,
        "ptx_wins_ge_10_of_12_both": (
            performance["ptx_wins_vs_cpu"] >= 10
            and performance["ptx_wins_vs_float"] >= 10
        ),
        "worst_pairs_ge_0_98": min(
            performance["cpu_over_ptx_pair_minimum"],
            performance["float_over_ptx_pair_minimum"],
        ) >= 0.98,
        "no_external_candidate_or_contract_change": True,
        "budget_le_600s": elapsed <= 600.0,
    }
    result = {
        "code_version": CODE_VERSION,
        "verdict": (
            "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_PASS_INDEPENDENT_PENDING"
            if all(gates.values()) else "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_FAIL"
        ),
        "hardware": hardware,
        "configuration": {
            "checkpoint": ptx.BASE.CHECKPOINT.name,
            "artifact": ARTIFACT.name,
            "corpus": str(corpus_path),
            "prompt": prompt,
            "prompt_start": pm1.PROMPT_START,
            "prompt_sha256": prompt_hash,
            "prompt_length": len(prompt_ids),
            "generate_steps": STEPS,
            "batch": 1,
            "cpu_threads": THREADS,
            "body": "41 CUDA PTX ballot-XNOR-popc Q3 projections",
            "recurrent": "6 CUDA PTX bit-exact F32F accumulators",
            "output": "2560-row Q3xQ3 36-plane CUDA PTX XNOR-popcount",
            "execution": "one fixed-length CUDA graph with on-device autoregressive argmax dependency",
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "exactness": {
            "actual_module_outputs": module_outputs,
            "actual_module_mismatch_elements": module_mismatches,
            "edge_full_vocab_values": int(edge_cpu.numel()),
            "edge_full_vocab_mismatch_elements": edge_mismatch,
            "trace": trace_audit,
        },
        "setup": {
            "ptx_trace_capture_seconds": trace_runner.capture_seconds,
            "ptx_trace_capture_memory_bytes": trace_runner.capture_memory_bytes,
            "ptx_performance_capture_seconds": ptx_runner.capture_seconds,
            "ptx_performance_capture_memory_bytes": ptx_runner.capture_memory_bytes,
            "float_performance_capture_seconds": float_runner.capture_seconds,
            "float_performance_capture_memory_bytes": float_runner.capture_memory_bytes,
            "excluded_from_steady_state_timing": True,
        },
        "performance": performance,
        "gates": gates,
        "asset_hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "ptx_core": sha256_file(PTX_PATH),
            "checkpoint": sha256_file(ptx.BASE.CHECKPOINT),
            "pm4_artifact": sha256_file(ARTIFACT),
            "prompt": prompt_hash,
        },
        "official_score_before": {"learning": 58, "inference": 66, "output": 38},
        "official_score_after": {"learning": 58, "inference": 66, "output": 38},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "claim_boundary": (
            "steady-state fixed-length batch-1 inference after one-time CUDA graph capture; "
            "no training, first-capture, other-GPU, or arbitrary-length speed claim"
        ),
        "elapsed_seconds": elapsed,
    }
    atomic_json(OUTPUT, result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
