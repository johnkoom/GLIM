#!/usr/bin/env python3
"""NVRTC-fused GLIM primitive-program compiler and analytic adjoint."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

import GLIM3_692_PRIMITIVE_PROGRAM_STATE_RECURRENCE_LOCAL as g692


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_701_PRIMITIVE_COMPILER_FUSED_CUDA_AUDIT.json"
ROLE_SIZES = (19, 21, 28)
ATOM_COUNT = len(g692.ATOM_NAMES)
ROWS = max(ROLE_SIZES) + 1
PROGRAMS = g692.primitive_programs()
MAXIMUM = max(len(program) for role in PROGRAMS for program in role)


def _program_initializers() -> tuple[str, str]:
    atom_roles: list[str] = []
    length_roles: list[str] = []
    for role, size in enumerate(ROLE_SIZES):
        atom_rows: list[str] = []
        lengths: list[str] = []
        for component in range(ROWS):
            program = PROGRAMS[role][component] if component < size else ()
            padded = list(program) + [0] * (MAXIMUM - len(program))
            atom_rows.append("{" + ",".join(str(value) for value in padded) + "}")
            lengths.append(str(len(program)))
        atom_roles.append("{" + ",".join(atom_rows) + "}")
        length_roles.append("{" + ",".join(lengths) + "}")
    return "{" + ",".join(atom_roles) + "}", "{" + ",".join(length_roles) + "}"


PROGRAM_INITIALIZER, LENGTH_INITIALIZER = _program_initializers()


CUDA_SOURCE = rf"""
#define ATOMS {ATOM_COUNT}
#define ROWS {ROWS}
#define MAXIMUM {MAXIMUM}
__device__ __constant__ int PROGRAMS[3][ROWS][MAXIMUM] = {PROGRAM_INITIALIZER};
__device__ __constant__ int LENGTHS[3][ROWS] = {LENGTH_INITIALIZER};

__device__ __forceinline__ float skew_value(int row, int col, const float* z) {{
  if (row == col) return 0.0f;
  if (row == 0 && col == 1) return z[0];
  if (row == 0 && col == 2) return z[1];
  if (row == 0 && col == 3) return z[2];
  if (row == 1 && col == 2) return z[3];
  if (row == 1 && col == 3) return z[4];
  if (row == 2 && col == 3) return z[5];
  if (col == 0 && row == 1) return -z[0];
  if (col == 0 && row == 2) return -z[1];
  if (col == 0 && row == 3) return -z[2];
  if (col == 1 && row == 2) return -z[3];
  if (col == 1 && row == 3) return -z[4];
  return -z[5];
}}

__device__ void make_atom(const float* raw, float* q, float* inverse) {{
  float z[6];
#pragma unroll
  for (int index = 0; index < 6; ++index) z[index] = tanhf(raw[index]) * 0.17f;
  float augmented[4][8];
#pragma unroll
  for (int row = 0; row < 4; ++row) {{
#pragma unroll
    for (int col = 0; col < 4; ++col) {{
      const float identity = row == col ? 1.0f : 0.0f;
      augmented[row][col] = identity - skew_value(row, col, z);
      augmented[row][4 + col] = identity;
    }}
  }}
#pragma unroll
  for (int pivot = 0; pivot < 4; ++pivot) {{
    int best = pivot;
    float magnitude = fabsf(augmented[pivot][pivot]);
    for (int row = pivot + 1; row < 4; ++row) {{
      float candidate = fabsf(augmented[row][pivot]);
      if (candidate > magnitude) {{ magnitude = candidate; best = row; }}
    }}
    if (best != pivot) {{
#pragma unroll
      for (int col = 0; col < 8; ++col) {{
        float temporary = augmented[pivot][col];
        augmented[pivot][col] = augmented[best][col];
        augmented[best][col] = temporary;
      }}
    }}
    const float divisor = augmented[pivot][pivot];
#pragma unroll
    for (int col = 0; col < 8; ++col) augmented[pivot][col] /= divisor;
#pragma unroll
    for (int row = 0; row < 4; ++row) {{
      if (row == pivot) continue;
      const float scale = augmented[row][pivot];
#pragma unroll
      for (int col = 0; col < 8; ++col)
        augmented[row][col] -= scale * augmented[pivot][col];
    }}
  }}
#pragma unroll
  for (int row = 0; row < 4; ++row)
#pragma unroll
    for (int col = 0; col < 4; ++col)
      inverse[row * 4 + col] = augmented[row][4 + col];
#pragma unroll
  for (int row = 0; row < 4; ++row) {{
#pragma unroll
    for (int col = 0; col < 4; ++col) {{
      float value = 0.0f;
#pragma unroll
      for (int inner = 0; inner < 4; ++inner) {{
        const float identity = inner == col ? 1.0f : 0.0f;
        value += inverse[row * 4 + inner]
               * (identity + skew_value(inner, col, z));
      }}
      q[row * 4 + col] = value;
    }}
  }}
}}

extern "C" __global__ void primitive_forward(
    const float* __restrict__ raw,
    const float* __restrict__ role_gate,
    float* __restrict__ output,
    int lanes) {{
  const int cell = (int)threadIdx.x;
  const int block = (int)blockIdx.x;
  const int role = block / lanes;
  const int lane = block - role * lanes;
  if (cell >= 16 || role >= 3) return;
  const int row4 = cell >> 2;
  const int col4 = cell & 3;
  __shared__ float atom_q[ATOMS * 16];
  __shared__ float atom_inverse[ATOMS * 16];
  __shared__ float value[16];
  __shared__ float scratch[16];
  if (cell == 0) {{
    for (int atom = 0; atom < ATOMS; ++atom) {{
      const long long raw_base = (((long long)role * ATOMS + atom) * lanes + lane) * 6;
      make_atom(raw + raw_base, atom_q + atom * 16, atom_inverse + atom * 16);
    }}
  }}
  __syncthreads();
  const float gate = tanhf(role_gate[role]);
  for (int component = 0; component < ROWS; ++component) {{
    value[cell] = row4 == col4 ? 1.0f : 0.0f;
    __syncthreads();
    const int length = LENGTHS[role][component];
    for (int position = 0; position < length; ++position) {{
      const int atom = PROGRAMS[role][component][position];
      float result = 0.0f;
#pragma unroll
      for (int inner = 0; inner < 4; ++inner)
        result += atom_q[atom * 16 + row4 * 4 + inner]
                * value[inner * 4 + col4];
      scratch[cell] = result;
      __syncthreads();
      value[cell] = scratch[cell];
      __syncthreads();
    }}
    const float identity = row4 == col4 ? 1.0f : 0.0f;
    const long long output_base = (((long long)role * ROWS + component) * lanes + lane) * 16;
    output[output_base + cell] = identity + gate * (value[cell] - identity);
  }}
}}

extern "C" __global__ void primitive_backward(
    const float* __restrict__ raw,
    const float* __restrict__ role_gate,
    const float* __restrict__ grad_output,
    float* __restrict__ grad_raw,
    float* __restrict__ grad_gate,
    int lanes) {{
  const int cell = (int)threadIdx.x;
  const int block = (int)blockIdx.x;
  const int role = block / lanes;
  const int lane = block - role * lanes;
  if (cell >= 16 || role >= 3) return;
  const int row4 = cell >> 2;
  const int col4 = cell & 3;
  __shared__ float atom_q[ATOMS * 16];
  __shared__ float atom_inverse[ATOMS * 16];
  __shared__ float prefixes[(MAXIMUM + 1) * 16];
  __shared__ float gradient[16];
  __shared__ float scratch[16];
  __shared__ float hessian[16];
  if (cell == 0) {{
    for (int atom = 0; atom < ATOMS; ++atom) {{
      const long long raw_base = (((long long)role * ATOMS + atom) * lanes + lane) * 6;
      make_atom(raw + raw_base, atom_q + atom * 16, atom_inverse + atom * 16);
    }}
  }}
  __syncthreads();
  float atom_gradient[ATOMS];
#pragma unroll
  for (int atom = 0; atom < ATOMS; ++atom) atom_gradient[atom] = 0.0f;
  const float gate = tanhf(role_gate[role]);
  for (int component = 0; component < ROWS; ++component) {{
    prefixes[cell] = row4 == col4 ? 1.0f : 0.0f;
    __syncthreads();
    const int length = LENGTHS[role][component];
    for (int position = 0; position < length; ++position) {{
      const int atom = PROGRAMS[role][component][position];
      float result = 0.0f;
#pragma unroll
      for (int inner = 0; inner < 4; ++inner)
        result += atom_q[atom * 16 + row4 * 4 + inner]
                * prefixes[position * 16 + inner * 4 + col4];
      prefixes[(position + 1) * 16 + cell] = result;
      __syncthreads();
    }}
    const long long output_base = (((long long)role * ROWS + component) * lanes + lane) * 16;
    const float incoming = grad_output[output_base + cell];
    const float identity = row4 == col4 ? 1.0f : 0.0f;
    atomicAdd(
        grad_gate + role,
        incoming * (prefixes[length * 16 + cell] - identity)
        * (1.0f - gate * gate));
    gradient[cell] = incoming * gate;
    __syncthreads();
    for (int position = length - 1; position >= 0; --position) {{
      const int atom = PROGRAMS[role][component][position];
      float q_gradient = 0.0f;
#pragma unroll
      for (int inner = 0; inner < 4; ++inner)
        q_gradient += gradient[row4 * 4 + inner]
                    * prefixes[position * 16 + col4 * 4 + inner];
      atom_gradient[atom] += q_gradient;
      float previous_gradient = 0.0f;
#pragma unroll
      for (int inner = 0; inner < 4; ++inner)
        previous_gradient += atom_q[atom * 16 + inner * 4 + row4]
                           * gradient[inner * 4 + col4];
      scratch[cell] = previous_gradient;
      __syncthreads();
      gradient[cell] = scratch[cell];
      __syncthreads();
    }}
  }}
  for (int atom = 0; atom < ATOMS; ++atom) {{
    gradient[cell] = atom_gradient[atom];
    __syncthreads();
    float left = 0.0f;
#pragma unroll
    for (int inner = 0; inner < 4; ++inner)
      left += atom_inverse[atom * 16 + inner * 4 + row4]
            * gradient[inner * 4 + col4];
    scratch[cell] = left;
    __syncthreads();
    float result = 0.0f;
#pragma unroll
    for (int inner = 0; inner < 4; ++inner) {{
      const float identity = col4 == inner ? 1.0f : 0.0f;
      result += scratch[row4 * 4 + inner]
              * (atom_q[atom * 16 + col4 * 4 + inner] + identity);
    }}
    hessian[cell] = result;
    __syncthreads();
    if (cell < 6) {{
      const int pair_row[6] = {{0, 0, 0, 1, 1, 2}};
      const int pair_col[6] = {{1, 2, 3, 2, 3, 3}};
      const int left_index = pair_row[cell] * 4 + pair_col[cell];
      const int right_index = pair_col[cell] * 4 + pair_row[cell];
      const long long raw_base = (((long long)role * ATOMS + atom) * lanes + lane) * 6;
      const float raw_value = raw[raw_base + cell];
      const float tangent = tanhf(raw_value);
      grad_raw[raw_base + cell] =
          (hessian[left_index] - hessian[right_index])
          * 0.17f * (1.0f - tangent * tangent);
    }}
    __syncthreads();
  }}
}}
"""


def _configure_nvrtc(nvrtc: Any) -> None:
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc.nvrtcCompileProgram.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
    ]
    nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTX.restype = ctypes.c_int
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]


class PrimitiveCompilerKernel:
    def __init__(self, device: torch.device) -> None:
        self.device = torch.device(device)
        props = torch.cuda.get_device_properties(self.device)
        if (props.major, props.minor) != (8, 6):
            raise RuntimeError(f"primitive compiler audited only for sm_86, got {props.major}.{props.minor}")
        torch.empty(1, device=self.device)
        lib_root = Path(torch.__file__).resolve().parent / "lib"
        self._dll_handle = os.add_dll_directory(str(lib_root))
        self.nvrtc = ctypes.WinDLL(str(lib_root / "nvrtc64_120_0.dll"))
        _configure_nvrtc(self.nvrtc)
        self.compile_options = ("--gpu-architecture=compute_86", "--std=c++14")
        started = time.perf_counter()
        ptx = self._compile()
        self.compile_seconds = time.perf_counter() - started
        self.driver = ctypes.WinDLL("nvcuda.dll")
        for name in (
            "cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel",
            "cuGetErrorName", "cuGetErrorString",
        ):
            getattr(self.driver, name).restype = ctypes.c_int
        self.module = ctypes.c_void_p()
        self._ptx = ctypes.create_string_buffer(ptx + b"\0")
        self._check(self.driver.cuModuleLoadData(
            ctypes.byref(self.module), ctypes.cast(self._ptx, ctypes.c_void_p)
        ), "cuModuleLoadData")
        self.forward_function = self._function(b"primitive_forward")
        self.backward_function = self._function(b"primitive_backward")

    def _compile(self) -> bytes:
        program = ctypes.c_void_p()
        code = self.nvrtc.nvrtcCreateProgram(
            ctypes.byref(program), CUDA_SOURCE.encode(), b"glim3_701_primitive.cu",
            0, None, None,
        )
        if code != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: {code}")
        try:
            encoded = [value.encode() for value in self.compile_options]
            options = (ctypes.c_char_p * len(encoded))(*encoded)
            code = self.nvrtc.nvrtcCompileProgram(program, len(encoded), options)
            if code != 0:
                size = ctypes.c_size_t()
                self.nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
                log = ctypes.create_string_buffer(max(1, size.value))
                self.nvrtc.nvrtcGetProgramLog(program, log)
                raise RuntimeError(
                    f"nvrtcCompileProgram failed: {code}\n{log.value.decode('utf-8', 'replace')}"
                )
            size = ctypes.c_size_t()
            if self.nvrtc.nvrtcGetPTXSize(program, ctypes.byref(size)) != 0:
                raise RuntimeError("nvrtcGetPTXSize failed")
            buffer = ctypes.create_string_buffer(size.value)
            if self.nvrtc.nvrtcGetPTX(program, buffer) != 0:
                raise RuntimeError("nvrtcGetPTX failed")
            return bytes(buffer.raw[:size.value])
        finally:
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(program))

    def _check(self, code: int, stage: str) -> None:
        if code == 0:
            return
        name = ctypes.c_char_p(); description = ctypes.c_char_p()
        self.driver.cuGetErrorName(code, ctypes.byref(name))
        self.driver.cuGetErrorString(code, ctypes.byref(description))
        raise RuntimeError(f"{stage}: {code} {name.value!r} {description.value!r}")

    def _function(self, name: bytes) -> ctypes.c_void_p:
        function = ctypes.c_void_p()
        self._check(self.driver.cuModuleGetFunction(
            ctypes.byref(function), self.module, ctypes.c_char_p(name)
        ), f"cuModuleGetFunction({name!r})")
        return function

    def _launch(self, function: ctypes.c_void_p, tensors: tuple[torch.Tensor, ...], lanes: int) -> None:
        values: list[Any] = [ctypes.c_uint64(value.data_ptr()) for value in tensors]
        values.append(ctypes.c_int32(lanes))
        params = (ctypes.c_void_p * len(values))(*[
            ctypes.cast(ctypes.byref(value), ctypes.c_void_p) for value in values
        ])
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        self._check(self.driver.cuLaunchKernel(
            function, 3 * lanes, 1, 1, 16, 1, 1, 0, stream, params, None
        ), "cuLaunchKernel")

    def forward(self, raw: torch.Tensor, gate: torch.Tensor, output: torch.Tensor) -> None:
        self._launch(self.forward_function, (raw, gate, output), raw.shape[2])

    def backward(
        self, raw: torch.Tensor, gate: torch.Tensor, grad_output: torch.Tensor,
        grad_raw: torch.Tensor, grad_gate: torch.Tensor,
    ) -> None:
        self._launch(
            self.backward_function,
            (raw, gate, grad_output, grad_raw, grad_gate), raw.shape[2],
        )


_KERNELS: dict[tuple[int, str], PrimitiveCompilerKernel] = {}


def kernel_for(device: torch.device) -> PrimitiveCompilerKernel:
    concrete = torch.device(device)
    index = torch.cuda.current_device() if concrete.index is None else concrete.index
    props = torch.cuda.get_device_properties(index)
    key = (index, str(props.uuid))
    if key not in _KERNELS:
        with torch.cuda.device(index):
            _KERNELS[key] = PrimitiveCompilerKernel(torch.device("cuda", index))
    return _KERNELS[key]


class FusedPrimitiveCompilerFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, raw: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if not raw.is_cuda or not gate.is_cuda or raw.dtype != torch.float32 or gate.dtype != torch.float32:
            raise ValueError("fused primitive compiler requires CUDA float32")
        if raw.shape[:2] != (3, ATOM_COUNT) or raw.shape[-1] != 6 or gate.shape != (3,):
            raise ValueError(f"invalid primitive shapes: {raw.shape}, {gate.shape}")
        raw = raw.contiguous(); gate = gate.contiguous()
        output = torch.empty((3, ROWS, raw.shape[2], 4, 4), device=raw.device, dtype=raw.dtype)
        kernel_for(raw.device).forward(raw, gate, output)
        ctx.save_for_backward(raw, gate)
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw, gate = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_raw = torch.empty_like(raw)
        grad_gate = torch.zeros_like(gate)
        kernel_for(raw.device).backward(raw, gate, grad_output, grad_raw, grad_gate)
        return grad_raw, grad_gate


def fused_compile(raw: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return FusedPrimitiveCompilerFunction.apply(raw, gate)


def reference_compile(raw: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    identity = torch.eye(4, device=raw.device, dtype=raw.dtype)
    value = torch.tanh(raw) * 0.17
    skew = raw.new_zeros(raw.shape[:-1] + (4, 4))
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    for index, (left, right) in enumerate(pairs):
        skew[..., left, right] = value[..., index]
        skew[..., right, left] = -value[..., index]
    atoms = torch.linalg.solve(identity - skew, identity + skew)
    outputs = []
    for role, size in enumerate(ROLE_SIZES):
        rows = []
        for component in range(ROWS):
            matrix = identity.expand(raw.shape[2], 4, 4)
            if component < size:
                for atom in PROGRAMS[role][component]:
                    matrix = atoms[role, atom] @ matrix
            rows.append(identity + torch.tanh(gate[role]) * (matrix - identity))
        outputs.append(torch.stack(rows))
    return torch.stack(outputs)


def audit(expected_uuid: str | None, output: Path) -> dict[str, Any]:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("audit requires one visible GPU")
    props = torch.cuda.get_device_properties(0)
    if expected_uuid and str(props.uuid).lower() != expected_uuid.lower():
        raise RuntimeError(f"wrong GPU: {props.uuid}; expected {expected_uuid}")
    generator = torch.Generator(device="cuda").manual_seed(701_992)
    raw_base = 0.11 * torch.randn(3, ATOM_COUNT, 2, 6, device="cuda", generator=generator)
    gate_base = torch.tensor((0.2, -0.1, 0.3), device="cuda")
    weight = torch.randn(3, ROWS, 2, 4, 4, device="cuda", generator=generator)
    ref_raw = raw_base.detach().clone().requires_grad_(True)
    ref_gate = gate_base.detach().clone().requires_grad_(True)
    reference = reference_compile(ref_raw, ref_gate)
    reference_grads = torch.autograd.grad((reference * weight).sum(), (ref_raw, ref_gate))
    fused_raw = raw_base.detach().clone().requires_grad_(True)
    fused_gate = gate_base.detach().clone().requires_grad_(True)
    observed = fused_compile(fused_raw, fused_gate)
    observed_grads = torch.autograd.grad((observed * weight).sum(), (fused_raw, fused_gate))
    torch.cuda.synchronize()
    forward_error = float((observed - reference).abs().max().cpu())
    gradient_errors = [
        float((left - right).abs().max().cpu())
        for left, right in zip(observed_grads, reference_grads)
    ]
    finite = bool(torch.isfinite(observed).all()) and all(
        bool(torch.isfinite(value).all()) for value in observed_grads
    )
    passed = finite and forward_error <= 2e-5 and max(gradient_errors) <= 2e-4
    kernel = kernel_for(torch.device("cuda"))
    report = {
        "experiment": "GLIM3_701_PRIMITIVE_COMPILER_FUSED_CUDA_AUDIT",
        "verdict": "FUSED_PRIMITIVE_COMPILER_PASS" if passed else "FUSED_PRIMITIVE_COMPILER_FAIL",
        "scope": "engineering equivalence only; no corpus, training, or score",
        "device": {"name": props.name, "uuid": str(props.uuid), "compute_capability": [props.major, props.minor]},
        "cuda_source_sha256": hashlib.sha256(CUDA_SOURCE.encode()).hexdigest(),
        "compile_options": kernel.compile_options,
        "compile_seconds": kernel.compile_seconds,
        "audits": {
            "shape": list(observed.shape),
            "forward_max_abs_error": forward_error,
            "gradient_max_abs_errors_raw_gate": gradient_errors,
            "finite": finite,
        },
        "claim_boundary": "Float32 forward and first-order gradient equivalence at the audited shape only.",
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(OUT))
    parser.add_argument("--expected-uuid")
    args = parser.parse_args()
    report = audit(args.expected_uuid, Path(args.output))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["verdict"] != "FUSED_PRIMITIVE_COMPILER_PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
