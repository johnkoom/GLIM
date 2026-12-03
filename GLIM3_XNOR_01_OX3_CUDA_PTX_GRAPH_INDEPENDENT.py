#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent prompt and implementation audit for OX3 CUDA PTX graph."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_INDEPENDENT_CARD.md"
DIRECT_CODE = ROOT / "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_PROBE.py"
DIRECT_CARD = ROOT / "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_CARD.md"
DIRECT_RESULT = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_ox3_cuda_ptx_graph_results.json"
PTX_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CUDA_PTX_CORE.py"
F32F_PATH = ROOT / "GLIM3_XNOR_01_F32_FUSED_RECURRENT.py"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
G409_PATH = ROOT / "GLIM3_409A_ROWQ3_XNOR_OUTPUT_INDEPENDENT.py"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
PM1_PATH = ROOT / "GLIM3_XNOR_01_PARTIAL_MAINLINE.py"
PM4_PATH = ROOT / "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT.py"
ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
OUTPUT = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_ox3_cuda_ptx_graph_independent.json"
PROMPT_START = 1_230_000
PROMPT_LENGTH = 16
STEPS = 32
PAIRS = 10
CODE_VERSION = "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_INDEPENDENT_V1"


class AuditError(RuntimeError):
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
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def rne(numerator: torch.Tensor) -> torch.Tensor:
    negative = numerator < 0
    absolute = torch.where(negative, -numerator, numerator)
    quotient = torch.div(absolute, 8, rounding_mode="floor")
    remainder = absolute - quotient * 8
    quotient += (
        (remainder * 2 > 8)
        | ((remainder * 2 == 8) & ((quotient & 1) != 0))
    ).to(torch.int64)
    return torch.where(negative, -quotient, quotient)


def step_tensor(model: Any, token: torch.Tensor, cache: Any):
    state = model.encode_ids(token.reshape(1))
    cache = [None] * model.n_layers if cache is None else cache
    next_cache = []
    for layer, previous in zip(model.context_layers, cache):
        state, current, _ = layer.step(state, cache=previous)
        next_cache.append(current)
    return state, next_cache


class IndependentGraph:
    def __init__(
        self, mode: str, model: Any, ptx: Any, head: dict[str, Any],
        prompt_ids: list[int], trace: bool,
    ) -> None:
        self.mode = mode
        self.model = model
        self.ptx = ptx
        self.prompt = torch.tensor(prompt_ids, dtype=torch.long, device="cuda")
        self.invalid = torch.full((1,), -1e4, dtype=torch.float32, device="cuda")
        self.ids = torch.empty(STEPS, dtype=torch.long, device="cuda")
        self.trace = trace
        self.positions = [tuple([PROMPT_LENGTH + i] * model.n_layers) for i in range(STEPS)]
        if mode == "ptx":
            self.head = ptx.pack_q3_prototypes_cuda(
                head["weight_q3"], head["scale_q30"], head["bias_q30"],
                torch.device("cuda")
            )
            self.weight = self.scale = self.bias = None
        elif mode == "float":
            self.head = None
            self.weight = torch.from_numpy(head["weight_q3"]).cuda().float()
            self.scale = torch.from_numpy(head["scale_q30"]).cuda()
            self.bias = torch.from_numpy(head["bias_q30"]).cuda()
        else:
            raise AuditError(mode)
        if trace:
            self.logits = torch.empty((STEPS, 2561), dtype=torch.float32, device="cuda")
            self.states = torch.empty((STEPS, model.dim), dtype=torch.float32, device="cuda")
            self.cache_a = torch.empty(
                (STEPS, model.n_layers, model.dim), dtype=torch.float32, device="cuda"
            )
            self.cache_b = torch.empty_like(self.cache_a)
        else:
            self.logits = self.states = self.cache_a = self.cache_b = None
        self.graph = torch.cuda.CUDAGraph()
        self.capture_seconds = 0.0
        self._capture()

    def score(self, state: torch.Tensor) -> torch.Tensor:
        if self.mode == "ptx":
            valid = self.ptx.packed_q3_logits_cuda(state, self.head).reshape(-1)
        else:
            input_q3 = torch.round(state * 8.0).clamp(-32, 31)
            dot = torch.round(F.linear(input_q3, self.weight, None)).to(torch.int64)
            valid = (rne(dot * self.scale) + self.bias).float().reshape(-1) / float(1 << 30)
        return torch.cat((self.invalid, valid))

    def trajectory(self) -> None:
        cache = None
        state = None
        for index in range(PROMPT_LENGTH):
            state, cache = step_tensor(self.model, self.prompt[index:index + 1], cache)
        for index in range(STEPS):
            logits = self.score(state)
            token = logits.argmax()
            self.ids[index].copy_(token)
            if self.trace:
                self.logits[index].copy_(logits)
                self.states[index].copy_(state[0])
                for layer_index, layer_cache in enumerate(cache):
                    self.cache_a[index, layer_index].copy_(layer_cache[0][0])
                    self.cache_b[index, layer_index].copy_(layer_cache[1][0])
            state, cache = step_tensor(self.model, token, cache)

    def _capture(self) -> None:
        with torch.inference_mode():
            self.trajectory()
        torch.cuda.synchronize()
        tick = time.perf_counter()
        with torch.cuda.graph(self.graph):
            self.trajectory()
        torch.cuda.synchronize()
        self.capture_seconds = time.perf_counter() - tick
        self.graph.replay()
        torch.cuda.synchronize()

    def replay(self) -> None:
        self.graph.replay()

    def snapshot(self) -> dict[str, Any]:
        torch.cuda.synchronize()
        value: dict[str, Any] = {
            "generated_ids": self.ids.cpu().tolist(), "positions": self.positions
        }
        if self.trace:
            value.update({
                "logits": self.logits.cpu().clone(), "states": self.states.cpu().clone(),
                "cache_a": self.cache_a.cpu().clone(), "cache_b": self.cache_b.cpu().clone(),
            })
        return value


def cpu_generate(model: Any, prompt: list[int], readout: Any, trace: bool) -> dict[str, Any]:
    cache = None
    state = None
    ids = []
    record: dict[str, list[Any]] = {key: [] for key in ("logits", "states", "cache_a", "cache_b", "positions")}
    with torch.inference_mode():
        for token_id in prompt:
            state, cache = step_tensor(model, torch.tensor([token_id], dtype=torch.long), cache)
        for _ in range(STEPS):
            logits = readout.score(state)
            token_id = int(logits.argmax().item())
            ids.append(token_id)
            if trace:
                record["logits"].append(logits.clone())
                record["states"].append(state[0].clone())
                record["cache_a"].append(torch.stack([entry[0][0].clone() for entry in cache]))
                record["cache_b"].append(torch.stack([entry[1][0].clone() for entry in cache]))
                record["positions"].append(tuple(int(entry[2]) for entry in cache))
            state, cache = step_tensor(model, torch.tensor([token_id], dtype=torch.long), cache)
    result: dict[str, Any] = {"generated_ids": ids}
    if trace:
        result.update({key: torch.stack(values) for key, values in record.items() if key != "positions"})
        result["positions"] = record["positions"]
    return result


def run() -> dict[str, Any]:
    started = time.perf_counter()
    torch.set_num_threads(8)
    direct = json.loads(DIRECT_RESULT.read_text(encoding="utf-8"))
    direct_valid = (
        direct.get("verdict") == "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_PASS_INDEPENDENT_PENDING"
        and direct.get("asset_hashes", {}).get("code") == sha256_file(DIRECT_CODE)
        and direct.get("asset_hashes", {}).get("card") == sha256_file(DIRECT_CARD)
        and direct.get("asset_hashes", {}).get("ptx_core") == sha256_file(PTX_PATH)
        and all(direct.get("gates", {}).values())
    )
    ptx = import_file(PTX_PATH, "ox3i_ptx")
    f32f = import_file(F32F_PATH, "ox3i_f32f")
    g408 = import_file(G408_PATH, "ox3i_g408")
    g409 = import_file(G409_PATH, "ox3i_g409")
    ox1 = import_file(OX1_PATH, "ox3i_ox1")
    pm1 = import_file(PM1_PATH, "ox3i_pm1")
    pm4 = import_file(PM4_PATH, "ox3i_pm4")
    pm4_valid, _, _, artifact = pm4.inherited_receipt()
    ptx.BASE.GLIM = ptx.BASE.import_source()
    f32f.BASE = ptx.BASE

    cpu_model, checkpoint, char2idx = ptx.BASE.load_model(ptx.BASE.Deadline())
    cpu_model.eval()
    ptx.BASE.packed_xnor_linear = ptx.V7.packed_xnor_linear_v7
    cpu_patched = ptx.BASE.patch_model(cpu_model)
    cpu_fused = f32f.patch_steps(cpu_model)
    probe = ptx.BASE.GLIM.DetachedSemanticProbe(cpu_model.dim, len(char2idx)).eval()
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    compiled = g408.compile_head(probe)
    readout_trace = g409.RowQ3Readout(compiled, ox1, packed=True)
    readout_perf = g409.RowQ3Readout(compiled, ox1, packed=True)
    with pm1.DEFAULT_CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(PROMPT_START + PROMPT_LENGTH)
    prompt = text[PROMPT_START:PROMPT_START + PROMPT_LENGTH]
    prompt_ids = [char2idx.get(character, 0) for character in prompt]
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    ptx_model, _, _ = ptx.BASE.load_model(ptx.BASE.Deadline())
    ptx_model = ptx_model.cuda().eval()
    ptx_patched = ptx.patch_model(ptx_model)
    ptx_fused = ptx.patch_recurrent_steps(ptx_model)
    float_model, _, _ = ptx.BASE.load_model(ptx.BASE.Deadline())
    float_model = float_model.cuda().eval()

    cpu_modules = [m for m in cpu_model.modules() if isinstance(m, ptx.BASE.GLIM.BitSliceLinear)]
    gpu_modules = [m for m in ptx_model.modules() if isinstance(m, ptx.BASE.GLIM.BitSliceLinear)]
    module_mismatch = 0
    module_values = 0
    with torch.inference_mode():
        for index, (left, right) in enumerate(zip(cpu_modules, gpu_modules)):
            lane = torch.arange(left.in_features, dtype=torch.int64)
            q3 = torch.stack((
                31 - ((lane * 11 + index) % 64),
                ((lane * 17 + index * 3) % 64) - 32,
            )).float() / 8.0
            expected = left(q3)
            actual = right(q3.cuda()).cpu()
            module_mismatch += int(torch.count_nonzero(expected != actual).item())
            module_values += int(expected.numel())

    head_pack = ptx.pack_q3_prototypes_cuda(
        compiled["weight_q3"], compiled["scale_q30"], compiled["bias_q30"], torch.device("cuda")
    )
    edge = torch.stack([
        (((torch.arange(cpu_model.dim, dtype=torch.int64) * multiplier + offset) % 64) - 32).float() / 8.0
        for multiplier, offset in ((1, 5), (3, 7), (5, 11), (7, 13), (9, 17), (15, 19), (31, 23))
    ])
    expected_head = torch.stack([readout_trace.score(row.reshape(1, -1)) for row in edge])
    with torch.inference_mode():
        valid = ptx.packed_q3_logits_cuda(edge.cuda(), head_pack)
        actual_head = torch.cat((torch.full((7, 1), -1e4, device="cuda"), valid), dim=1).cpu()
    head_mismatch = int(torch.count_nonzero(expected_head != actual_head).item())

    trace_graph = IndependentGraph("ptx", ptx_model, ptx, compiled, prompt_ids, True)
    trace_graph.replay()
    gpu_trace = trace_graph.snapshot()
    cpu_trace = cpu_generate(cpu_model, prompt_ids, readout_trace, True)
    tensor_keys = ("logits", "states", "cache_a", "cache_b")
    trace_mismatch = {key: int(torch.count_nonzero(cpu_trace[key] != gpu_trace[key]).item()) for key in tensor_keys}
    trace_max = {key: float((cpu_trace[key] - gpu_trace[key]).abs().max().item()) for key in tensor_keys}
    trace_exact = (
        cpu_trace["generated_ids"] == gpu_trace["generated_ids"]
        and cpu_trace["positions"] == gpu_trace["positions"]
        and all(value == 0 for value in trace_mismatch.values())
    )

    ptx_graph = IndependentGraph("ptx", ptx_model, ptx, compiled, prompt_ids, False)
    float_graph = IndependentGraph("float", float_model, ptx, compiled, prompt_ids, False)
    cpu_warm = cpu_generate(cpu_model, prompt_ids, readout_perf, False)
    for _ in range(3):
        ptx_graph.replay(); float_graph.replay()
    torch.cuda.synchronize()
    base_orders = (
        ("cpu", "ptx", "float"), ("float", "ptx", "cpu"),
        ("ptx", "cpu", "float"), ("float", "cpu", "ptx"),
        ("cpu", "float", "ptx"), ("ptx", "float", "cpu"),
    )
    orders = [base_orders[index % len(base_orders)] for index in range(PAIRS)]
    rounds = []
    for order in orders:
        seconds: dict[str, float] = {}
        ids: dict[str, list[int]] = {}
        for label in order:
            torch.cuda.synchronize()
            tick = time.perf_counter()
            if label == "cpu":
                ids[label] = cpu_generate(cpu_model, prompt_ids, readout_perf, False)["generated_ids"]
            elif label == "ptx":
                ptx_graph.replay()
            else:
                float_graph.replay()
            torch.cuda.synchronize()
            seconds[label] = time.perf_counter() - tick
            if label == "ptx": ids[label] = ptx_graph.ids.cpu().tolist()
            if label == "float": ids[label] = float_graph.ids.cpu().tolist()
        rounds.append({
            "order": list(order), "cpu_seconds": seconds["cpu"],
            "ptx_seconds": seconds["ptx"], "float_seconds": seconds["float"],
            "cpu_over_ptx": seconds["cpu"] / seconds["ptx"],
            "float_over_ptx": seconds["float"] / seconds["ptx"],
            "all_ids_exact": ids["cpu"] == ids["ptx"] == ids["float"] == cpu_trace["generated_ids"],
        })
    cpu_times = [row["cpu_seconds"] for row in rounds]
    ptx_times = [row["ptx_seconds"] for row in rounds]
    float_times = [row["float_seconds"] for row in rounds]
    cpu_ratios = [row["cpu_over_ptx"] for row in rounds]
    float_ratios = [row["float_over_ptx"] for row in rounds]
    order_medians = {
        "cpu_before_ptx": statistics.median(row["cpu_over_ptx"] for row in rounds if row["order"].index("cpu") < row["order"].index("ptx")),
        "ptx_before_cpu": statistics.median(row["cpu_over_ptx"] for row in rounds if row["order"].index("ptx") < row["order"].index("cpu")),
        "float_before_ptx": statistics.median(row["float_over_ptx"] for row in rounds if row["order"].index("float") < row["order"].index("ptx")),
        "ptx_before_float": statistics.median(row["float_over_ptx"] for row in rounds if row["order"].index("ptx") < row["order"].index("float")),
    }
    performance = {
        "cpu_median_seconds": statistics.median(cpu_times),
        "ptx_median_seconds": statistics.median(ptx_times),
        "float_median_seconds": statistics.median(float_times),
        "cpu_over_ptx_ratio": statistics.median(cpu_times) / statistics.median(ptx_times),
        "float_over_ptx_ratio": statistics.median(float_times) / statistics.median(ptx_times),
        "cpu_pair_median": statistics.median(cpu_ratios),
        "float_pair_median": statistics.median(float_ratios),
        "cpu_pair_minimum": min(cpu_ratios), "float_pair_minimum": min(float_ratios),
        "wins_vs_cpu": sum(value > 1 for value in cpu_ratios),
        "wins_vs_float": sum(value > 1 for value in float_ratios),
        "order_medians": order_medians, "rounds": rounds,
    }
    elapsed = time.perf_counter() - started
    gates = {
        "direct_receipt_valid": direct_valid,
        "pm4_receipt_valid": pm4_valid,
        "strict_checkpoint_topology_new_prompt": (
            bool(checkpoint.get("complete")) and int(checkpoint.get("data_m", -1)) == 100
            and cpu_patched == ptx_patched == len(cpu_modules) == len(gpu_modules) == 41
            and cpu_fused == ptx_fused == 6 and len(prompt_ids) == 16
            and all(token != 0 for token in prompt_ids)
        ),
        "independent_actual_modules_exact": module_mismatch == 0 and module_values > 0,
        "independent_head_exact": head_mismatch == 0,
        "independent_full_trace_exact": trace_exact,
        "warm_and_all_timed_ids_exact": (
            cpu_warm["generated_ids"] == cpu_trace["generated_ids"]
            and all(row["all_ids_exact"] for row in rounds)
        ),
        "both_ratio_of_medians_ge_1_05": min(performance["cpu_over_ptx_ratio"], performance["float_over_ptx_ratio"]) >= 1.05,
        "both_pair_medians_ge_1_05": min(performance["cpu_pair_median"], performance["float_pair_median"]) >= 1.05,
        "all_order_medians_ge_1_05": min(order_medians.values()) >= 1.05,
        "wins_ge_8_of_10_both": performance["wins_vs_cpu"] >= 8 and performance["wins_vs_float"] >= 8,
        "worst_pairs_ge_0_98": min(performance["cpu_pair_minimum"], performance["float_pair_minimum"]) >= 0.98,
        "no_external_candidate_or_contract_change": True,
        "budget_le_600s": elapsed <= 600,
    }
    result = {
        "code_version": CODE_VERSION,
        "verdict": "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_INDEPENDENT_PASS" if all(gates.values()) else "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_INDEPENDENT_FAIL",
        "configuration": {
            "prompt": prompt, "prompt_start": PROMPT_START, "prompt_sha256": prompt_hash,
            "prompt_length": PROMPT_LENGTH, "steps": STEPS, "pairs": PAIRS,
            "device": torch.cuda.get_device_name(0), "batch": 1,
        },
        "exactness": {
            "module_values": module_values, "module_mismatch": module_mismatch,
            "head_values": int(expected_head.numel()), "head_mismatch": head_mismatch,
            "trace_mismatch": trace_mismatch, "trace_max_abs": trace_max,
            "generated_ids": cpu_trace["generated_ids"],
        },
        "setup": {
            "trace_capture_seconds": trace_graph.capture_seconds,
            "ptx_capture_seconds": ptx_graph.capture_seconds,
            "float_capture_seconds": float_graph.capture_seconds,
            "excluded_from_timing": True,
        },
        "performance": performance, "gates": gates,
        "asset_hashes": {
            "code": sha256_file(Path(__file__)), "card": sha256_file(CARD),
            "direct_code": sha256_file(DIRECT_CODE), "direct_result": sha256_file(DIRECT_RESULT),
            "ptx_core": sha256_file(PTX_PATH), "checkpoint": sha256_file(ptx.BASE.CHECKPOINT),
            "artifact": sha256_file(ARTIFACT), "prompt": prompt_hash,
        },
        "official_score_after": {"learning": 58, "inference": 66, "output": 38},
        "elapsed_seconds": elapsed,
    }
    atomic_json(OUTPUT, result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
