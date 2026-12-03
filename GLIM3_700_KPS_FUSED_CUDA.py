#!/usr/bin/env python3
"""NVRTC-fused n=4 Kronecker Program State scan and exact adjoint."""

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


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_700_KPS_FUSED_CUDA_AUDIT.json"
MODE_SIZE = 4
STATE_SIZE = MODE_SIZE**3


CUDA_SOURCE = r"""
extern "C" __global__ void kps4_forward(
    const float* __restrict__ factor_a,
    const float* __restrict__ factor_b,
    const float* __restrict__ factor_c,
    const float* __restrict__ bias,
    float* __restrict__ states,
    int batch_size,
    int length,
    int lanes) {
  const int cell = (int)threadIdx.x;
  if (cell >= 64) return;
  const int stream = (int)blockIdx.x;
  if (stream >= batch_size * lanes) return;
  const int batch = stream / lanes;
  const int lane = stream - batch * lanes;
  const int i = cell >> 4;
  const int j = (cell >> 2) & 3;
  const int k = cell & 3;
  __shared__ float state[64];
  __shared__ float after_c[64];
  __shared__ float after_bc[64];
  state[cell] = 0.0f;
  __syncthreads();
  for (int position = 0; position < length; ++position) {
    const long long row = ((long long)batch * length + position) * lanes + lane;
    const long long factor_base = row * 16;
    const long long state_base = row * 64;
    float value_c = 0.0f;
#pragma unroll
    for (int source = 0; source < 4; ++source) {
      value_c += factor_c[factor_base + k * 4 + source]
               * state[(i * 4 + j) * 4 + source];
    }
    after_c[cell] = value_c;
    __syncthreads();
    float value_bc = 0.0f;
#pragma unroll
    for (int source = 0; source < 4; ++source) {
      value_bc += factor_b[factor_base + j * 4 + source]
                * after_c[(i * 4 + source) * 4 + k];
    }
    after_bc[cell] = value_bc;
    __syncthreads();
    float value = bias[state_base + cell];
#pragma unroll
    for (int source = 0; source < 4; ++source) {
      value += factor_a[factor_base + i * 4 + source]
             * after_bc[(source * 4 + j) * 4 + k];
    }
    state[cell] = value;
    states[state_base + cell] = value;
    __syncthreads();
  }
}

extern "C" __global__ void kps4_backward(
    const float* __restrict__ factor_a,
    const float* __restrict__ factor_b,
    const float* __restrict__ factor_c,
    const float* __restrict__ states,
    const float* __restrict__ grad_output,
    float* __restrict__ grad_a,
    float* __restrict__ grad_b,
    float* __restrict__ grad_c,
    float* __restrict__ grad_bias,
    int batch_size,
    int length,
    int lanes) {
  const int cell = (int)threadIdx.x;
  if (cell >= 64) return;
  const int stream = (int)blockIdx.x;
  if (stream >= batch_size * lanes) return;
  const int batch = stream / lanes;
  const int lane = stream - batch * lanes;
  const int i = cell >> 4;
  const int j = (cell >> 2) & 3;
  const int k = cell & 3;
  __shared__ float previous[64];
  __shared__ float after_c[64];
  __shared__ float after_bc[64];
  __shared__ float lambda[64];
  __shared__ float lambda_a[64];
  __shared__ float lambda_ab[64];
  __shared__ float propagated[64];
  lambda[cell] = 0.0f;
  __syncthreads();
  for (int position = length - 1; position >= 0; --position) {
    const long long row = ((long long)batch * length + position) * lanes + lane;
    const long long factor_base = row * 16;
    const long long state_base = row * 64;
    lambda[cell] += grad_output[state_base + cell];
    grad_bias[state_base + cell] = lambda[cell];
    if (position == 0) {
      previous[cell] = 0.0f;
    } else {
      const long long previous_row =
          ((long long)batch * length + position - 1) * lanes + lane;
      previous[cell] = states[previous_row * 64 + cell];
    }
    __syncthreads();
    float value_c = 0.0f;
#pragma unroll
    for (int source = 0; source < 4; ++source) {
      value_c += factor_c[factor_base + k * 4 + source]
               * previous[(i * 4 + j) * 4 + source];
    }
    after_c[cell] = value_c;
    __syncthreads();
    float value_bc = 0.0f;
#pragma unroll
    for (int source = 0; source < 4; ++source) {
      value_bc += factor_b[factor_base + j * 4 + source]
                * after_c[(i * 4 + source) * 4 + k];
    }
    after_bc[cell] = value_bc;
    float adjoint_a = 0.0f;
#pragma unroll
    for (int target = 0; target < 4; ++target) {
      adjoint_a += factor_a[factor_base + target * 4 + i]
                 * lambda[(target * 4 + j) * 4 + k];
    }
    lambda_a[cell] = adjoint_a;
    __syncthreads();
    float adjoint_ab = 0.0f;
#pragma unroll
    for (int target = 0; target < 4; ++target) {
      adjoint_ab += factor_b[factor_base + target * 4 + j]
                  * lambda_a[(i * 4 + target) * 4 + k];
    }
    lambda_ab[cell] = adjoint_ab;
    __syncthreads();
    if (cell < 16) {
      const int row4 = cell >> 2;
      const int col4 = cell & 3;
      float value_a = 0.0f;
      float value_b = 0.0f;
      float value_c_grad = 0.0f;
#pragma unroll
      for (int first = 0; first < 4; ++first) {
#pragma unroll
        for (int second = 0; second < 4; ++second) {
          value_a += lambda[(row4 * 4 + first) * 4 + second]
                   * after_bc[(col4 * 4 + first) * 4 + second];
          value_b += lambda_a[(first * 4 + row4) * 4 + second]
                   * after_c[(first * 4 + col4) * 4 + second];
          value_c_grad += lambda_ab[(first * 4 + second) * 4 + row4]
                        * previous[(first * 4 + second) * 4 + col4];
        }
      }
      grad_a[factor_base + cell] = value_a;
      grad_b[factor_base + cell] = value_b;
      grad_c[factor_base + cell] = value_c_grad;
    }
    float next_lambda = 0.0f;
#pragma unroll
    for (int target = 0; target < 4; ++target) {
      next_lambda += factor_c[factor_base + target * 4 + k]
                   * lambda_ab[(i * 4 + j) * 4 + target];
    }
    propagated[cell] = next_lambda;
    __syncthreads();
    lambda[cell] = propagated[cell];
    __syncthreads();
  }
}
"""


def _error_name(driver: Any, code: int) -> str:
    name = ctypes.c_char_p()
    description = ctypes.c_char_p()
    driver.cuGetErrorName(code, ctypes.byref(name))
    driver.cuGetErrorString(code, ctypes.byref(description))
    left = name.value.decode("ascii", "replace") if name.value else "?"
    right = description.value.decode("utf-8", "replace") if description.value else "?"
    return f"{code} {left}: {right}"


class FusedKPS4Kernel:
    """Context-local NVRTC module for one-block-per-(batch,lane) KPS scans."""

    def __init__(self, device: torch.device) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        self.device = torch.device(device)
        props = torch.cuda.get_device_properties(self.device)
        if (props.major, props.minor) != (8, 6):
            raise RuntimeError(
                f"GLIM3-700 fused kernel is audited only for sm_86, got sm_{props.major}{props.minor}"
            )
        torch.empty(1, device=self.device)
        torch_root = Path(torch.__file__).resolve().parent
        lib_root = torch_root / "lib"
        self._dll_handle = os.add_dll_directory(str(lib_root))
        nvrtc_path = lib_root / "nvrtc64_120_0.dll"
        if not nvrtc_path.exists():
            raise RuntimeError(f"bundled NVRTC is missing: {nvrtc_path}")
        self.nvrtc = ctypes.WinDLL(str(nvrtc_path))
        self._configure_nvrtc()
        self.compile_options = (
            f"--gpu-architecture=compute_{props.major}{props.minor}",
            "--std=c++14",
        )
        started = time.perf_counter()
        ptx = self._compile(CUDA_SOURCE, self.compile_options)
        self.compile_seconds = time.perf_counter() - started
        self.driver = ctypes.WinDLL("nvcuda.dll")
        self._configure_driver()
        self.module = ctypes.c_void_p()
        self._ptx_buffer = ctypes.create_string_buffer(ptx + b"\0")
        self._check(
            self.driver.cuModuleLoadData(
                ctypes.byref(self.module),
                ctypes.cast(self._ptx_buffer, ctypes.c_void_p),
            ),
            "cuModuleLoadData",
        )
        self.forward_function = self._function(b"kps4_forward")
        self.backward_function = self._function(b"kps4_backward")

    def _configure_nvrtc(self) -> None:
        program_pointer = ctypes.POINTER(ctypes.c_void_p)
        self.nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
        self.nvrtc.nvrtcCreateProgram.argtypes = [
            program_pointer, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
        self.nvrtc.nvrtcCompileProgram.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
        ]
        self.nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
        self.nvrtc.nvrtcGetPTXSize.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
        ]
        self.nvrtc.nvrtcGetPTX.restype = ctypes.c_int
        self.nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
        self.nvrtc.nvrtcGetProgramLogSize.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
        ]
        self.nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
        self.nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int
        self.nvrtc.nvrtcDestroyProgram.argtypes = [program_pointer]

    def _nvrtc_log(self, program: ctypes.c_void_p) -> str:
        size = ctypes.c_size_t()
        if self.nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size)) != 0:
            return "NVRTC log unavailable"
        buffer = ctypes.create_string_buffer(max(1, size.value))
        if self.nvrtc.nvrtcGetProgramLog(program, buffer) != 0:
            return "NVRTC log unavailable"
        return buffer.value.decode("utf-8", "replace").strip()

    def _compile(self, source: str, options: tuple[str, ...]) -> bytes:
        program = ctypes.c_void_p()
        code = self.nvrtc.nvrtcCreateProgram(
            ctypes.byref(program), source.encode("utf-8"), b"glim3_700_kps.cu",
            0, None, None,
        )
        if code != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: {code}")
        try:
            encoded = [value.encode("ascii") for value in options]
            option_array = (ctypes.c_char_p * len(encoded))(*encoded)
            code = self.nvrtc.nvrtcCompileProgram(
                program, len(encoded), option_array
            )
            if code != 0:
                raise RuntimeError(
                    f"nvrtcCompileProgram failed: {code}\n{self._nvrtc_log(program)}"
                )
            size = ctypes.c_size_t()
            code = self.nvrtc.nvrtcGetPTXSize(program, ctypes.byref(size))
            if code != 0:
                raise RuntimeError(f"nvrtcGetPTXSize failed: {code}")
            buffer = ctypes.create_string_buffer(size.value)
            code = self.nvrtc.nvrtcGetPTX(program, buffer)
            if code != 0:
                raise RuntimeError(f"nvrtcGetPTX failed: {code}")
            return bytes(buffer.raw[: size.value])
        finally:
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(program))

    def _configure_driver(self) -> None:
        for name in (
            "cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel",
            "cuGetErrorName", "cuGetErrorString",
        ):
            getattr(self.driver, name).restype = ctypes.c_int
        self.driver.cuModuleLoadData.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        self.driver.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p,
        ]
        self.driver.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        self.driver.cuGetErrorName.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
        ]
        self.driver.cuGetErrorString.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
        ]

    def _check(self, code: int, stage: str) -> None:
        if code != 0:
            raise RuntimeError(f"{stage}: {_error_name(self.driver, code)}")

    def _function(self, name: bytes) -> ctypes.c_void_p:
        value = ctypes.c_void_p()
        self._check(
            self.driver.cuModuleGetFunction(
                ctypes.byref(value), self.module, ctypes.c_char_p(name)
            ),
            f"cuModuleGetFunction({name.decode()})",
        )
        return value

    def _launch(
        self, function: ctypes.c_void_p, tensors: tuple[torch.Tensor, ...],
        batch: int, length: int, lanes: int,
    ) -> None:
        values: list[Any] = [ctypes.c_uint64(value.data_ptr()) for value in tensors]
        values.extend((ctypes.c_int32(batch), ctypes.c_int32(length), ctypes.c_int32(lanes)))
        params = (ctypes.c_void_p * len(values))(*[
            ctypes.cast(ctypes.byref(value), ctypes.c_void_p) for value in values
        ])
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        self._check(
            self.driver.cuLaunchKernel(
                function, batch * lanes, 1, 1, 64, 1, 1, 0, stream, params, None
            ),
            "cuLaunchKernel",
        )

    def forward(
        self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
        bias: torch.Tensor, output: torch.Tensor,
    ) -> None:
        batch, length, lanes = bias.shape[:3]
        self._launch(
            self.forward_function, (a, b, c, bias, output),
            batch, length, lanes,
        )

    def backward(
        self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
        states: torch.Tensor, grad_output: torch.Tensor,
        grad_a: torch.Tensor, grad_b: torch.Tensor, grad_c: torch.Tensor,
        grad_bias: torch.Tensor,
    ) -> None:
        batch, length, lanes = states.shape[:3]
        self._launch(
            self.backward_function,
            (a, b, c, states, grad_output, grad_a, grad_b, grad_c, grad_bias),
            batch, length, lanes,
        )


_KERNELS: dict[tuple[int, str], FusedKPS4Kernel] = {}


def kernel_for(device: torch.device) -> FusedKPS4Kernel:
    concrete = torch.device(device)
    index = torch.cuda.current_device() if concrete.index is None else concrete.index
    props = torch.cuda.get_device_properties(index)
    key = (index, str(props.uuid))
    if key not in _KERNELS:
        with torch.cuda.device(index):
            _KERNELS[key] = FusedKPS4Kernel(torch.device("cuda", index))
    return _KERNELS[key]


def _validate(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, bias: torch.Tensor) -> None:
    if not (a.is_cuda and b.is_cuda and c.is_cuda and bias.is_cuda):
        raise ValueError("fused KPS scan requires CUDA tensors")
    if not (a.dtype == b.dtype == c.dtype == bias.dtype == torch.float32):
        raise ValueError("fused KPS scan requires float32 tensors")
    if a.shape != b.shape or a.shape != c.shape:
        raise ValueError(f"factor shape mismatch: {a.shape}, {b.shape}, {c.shape}")
    if a.ndim != 5 or a.shape[-2:] != (4, 4):
        raise ValueError(f"factors must be [B,T,L,4,4], got {a.shape}")
    if bias.shape != (*a.shape[:3], 4, 4, 4):
        raise ValueError(f"bias must be [B,T,L,4,4,4], got {bias.shape}")
    if not (a.device == b.device == c.device == bias.device):
        raise ValueError("all fused KPS tensors must share one device")


class FusedKPS4Function(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, a: torch.Tensor, b: torch.Tensor,
        c: torch.Tensor, bias: torch.Tensor,
    ) -> torch.Tensor:
        _validate(a, b, c, bias)
        if not (a.is_contiguous() and b.is_contiguous() and c.is_contiguous() and bias.is_contiguous()):
            raise ValueError("internal fused KPS inputs must be contiguous")
        output = torch.empty_like(bias)
        kernel_for(a.device).forward(a, b, c, bias, output)
        ctx.save_for_backward(a, b, c, output)
        return output

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        a, b, c, states = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_a = torch.empty_like(a)
        grad_b = torch.empty_like(b)
        grad_c = torch.empty_like(c)
        grad_bias = torch.empty_like(states)
        kernel_for(a.device).backward(
            a, b, c, states, grad_output,
            grad_a, grad_b, grad_c, grad_bias,
        )
        return grad_a, grad_b, grad_c, grad_bias


def fused_kps4_scan(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, bias: torch.Tensor,
) -> torch.Tensor:
    """Run the exact n=4 recurrence with a fused CUDA forward/backward pair."""
    _validate(a, b, c, bias)
    return FusedKPS4Function.apply(
        a.contiguous(), b.contiguous(), c.contiguous(), bias.contiguous()
    )


def reference_scan(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, bias: torch.Tensor,
) -> torch.Tensor:
    state = torch.zeros_like(bias[:, 0])
    rows = []
    for position in range(bias.shape[1]):
        state = torch.einsum(
            "blip,bljq,blkr,blpqr->blijk",
            a[:, position], b[:, position], c[:, position], state,
        ) + bias[:, position]
        rows.append(state)
    return torch.stack(rows, dim=1)


def audit(expected_uuid: str | None, output: Path) -> dict[str, Any]:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("audit requires exactly one CUDA_VISIBLE_DEVICES target")
    props = torch.cuda.get_device_properties(0)
    if expected_uuid and str(props.uuid).lower() != expected_uuid.lower():
        raise RuntimeError(f"wrong GPU UUID: {props.uuid}; expected {expected_uuid}")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(700_995)
    batch, length, lanes = 2, 9, 2
    identity = torch.eye(4, device=device).reshape(1, 1, 1, 4, 4)
    originals = [
        identity + 0.01 * torch.randn(
            batch, length, lanes, 4, 4, device=device, generator=generator
        )
        for _ in range(3)
    ]
    original_bias = 0.03 * torch.randn(
        batch, length, lanes, 4, 4, 4, device=device, generator=generator
    )
    weight = torch.randn(
        batch, length, lanes, 4, 4, 4, device=device, generator=generator
    )
    reference_values = [value.detach().clone().requires_grad_(True) for value in originals]
    reference_bias = original_bias.detach().clone().requires_grad_(True)
    reference = reference_scan(*reference_values, reference_bias)
    reference_grads = torch.autograd.grad(
        (reference * weight).sum(), (*reference_values, reference_bias)
    )
    fused_values = [value.detach().clone().requires_grad_(True) for value in originals]
    fused_bias = original_bias.detach().clone().requires_grad_(True)
    fused = fused_kps4_scan(*fused_values, fused_bias)
    fused_grads = torch.autograd.grad(
        (fused * weight).sum(), (*fused_values, fused_bias)
    )
    torch.cuda.synchronize()
    forward_error = float((fused - reference).abs().max().cpu())
    gradient_errors = [
        float((left - right).abs().max().cpu())
        for left, right in zip(fused_grads, reference_grads)
    ]
    finite = bool(torch.isfinite(fused).all()) and all(
        bool(torch.isfinite(value).all()) for value in fused_grads
    )
    # The screen shape catches indexing and launch-scaling failures without training.
    full_a = identity.expand(2, 128, 8, 4, 4).contiguous()
    full_bias = torch.zeros(2, 128, 8, 4, 4, 4, device=device)
    full = fused_kps4_scan(full_a, full_a, full_a, full_bias)
    torch.cuda.synchronize()
    full_shape_ok = tuple(full.shape) == (2, 128, 8, 4, 4, 4)
    full_zero_error = float(full.abs().max().cpu())
    kernel = kernel_for(device)
    passed = (
        finite and forward_error <= 2e-5 and max(gradient_errors) <= 2e-4
        and full_shape_ok and full_zero_error == 0.0
    )
    report = {
        "experiment": "GLIM3_700_KPS_FUSED_CUDA_AUDIT",
        "verdict": "FUSED_KPS_KERNEL_PASS" if passed else "FUSED_KPS_KERNEL_FAIL",
        "scope": "engineering equivalence only; no corpus, training, or score",
        "device": {
            "name": props.name,
            "uuid": str(props.uuid),
            "compute_capability": [props.major, props.minor],
        },
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_source_sha256": hashlib.sha256(CUDA_SOURCE.encode("utf-8")).hexdigest(),
        "compile_options": kernel.compile_options,
        "compile_seconds": kernel.compile_seconds,
        "audits": {
            "reference_shape": list(reference.shape),
            "forward_max_abs_error": forward_error,
            "gradient_max_abs_errors_a_b_c_bias": gradient_errors,
            "finite": finite,
            "full_plate_shape": list(full.shape),
            "full_plate_shape_ok": full_shape_ok,
            "zero_recurrence_max_abs_error": full_zero_error,
        },
        "claim_boundary": "Passing proves float32 forward and first-order adjoint equivalence at audited shapes only.",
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
    if report["verdict"] != "FUSED_KPS_KERNEL_PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
