from __future__ import annotations

import ctypes
import json
import time
from pathlib import Path

import torch


EXPECTED_UUID = "05c876f0-2ac7-8e9f-f7b0-55d4d0b9aa13"
OUT_PATH = Path(__file__).with_suffix(".json")

PTX = r"""
.version 7.1
.target sm_80
.address_size 64

.visible .entry glim_bmma_probe(
    .param .u64 out_ptr
)
{
    .reg .pred %p0;
    .reg .b32 %lane;
    .reg .b32 %a<4>, %b<2>, %c<4>, %dx<4>, %da<4>;
    .reg .b64 %out, %out4;

    ld.param.u64 %out, [out_ptr];
    mov.u32 %lane, %laneid;

    mov.u32 %a0, 0xffffffff;
    mov.u32 %a1, 0xffffffff;
    mov.u32 %a2, 0xffffffff;
    mov.u32 %a3, 0xffffffff;
    mov.u32 %b0, 0xffffffff;
    mov.u32 %b1, 0xffffffff;
    mov.u32 %c0, 0;
    mov.u32 %c1, 0;
    mov.u32 %c2, 0;
    mov.u32 %c3, 0;

    mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc
      {%dx0, %dx1, %dx2, %dx3},
      {%a0, %a1, %a2, %a3},
      {%b0, %b1},
      {%c0, %c1, %c2, %c3};

    mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc
      {%da0, %da1, %da2, %da3},
      {%a0, %a1, %a2, %a3},
      {%b0, %b1},
      {%c0, %c1, %c2, %c3};

    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.global.u32 [%out], %dx0;
    add.u64 %out4, %out, 4;
    @%p0 st.global.u32 [%out4], %da0;
    ret;
}
"""


def check(code: int, label: str, driver: ctypes.WinDLL) -> None:
    if code == 0:
        return
    name_ptr = ctypes.c_char_p()
    text_ptr = ctypes.c_char_p()
    driver.cuGetErrorName(code, ctypes.byref(name_ptr))
    driver.cuGetErrorString(code, ctypes.byref(text_ptr))
    name = name_ptr.value.decode("ascii", "replace") if name_ptr.value else "?"
    text = text_ptr.value.decode("utf-8", "replace") if text_ptr.value else "?"
    raise RuntimeError(f"{label}: {code} {name}: {text}")


def main() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("probe requires exactly one CUDA_VISIBLE_DEVICES target")
    props = torch.cuda.get_device_properties(0)
    uuid = str(props.uuid)
    if uuid != EXPECTED_UUID:
        raise RuntimeError(f"wrong GPU UUID: {uuid}; expected idle 3060 Ti {EXPECTED_UUID}")
    if (props.major, props.minor) != (8, 6):
        raise RuntimeError(f"BMMA probe is sealed for sm_86, got {props.major}.{props.minor}")

    # Create the primary CUDA context before loading PTX through the driver API.
    output = torch.full((2,), -1, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()

    driver = ctypes.WinDLL("nvcuda.dll")
    driver.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    driver.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    driver.cuModuleLoadDataEx.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    driver.cuModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p
    ]
    driver.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    driver.cuModuleUnload.argtypes = [ctypes.c_void_p]

    module = ctypes.c_void_p()
    ptx_bytes = PTX.encode("ascii") + b"\0"
    ptx_buf = ctypes.create_string_buffer(ptx_bytes)
    info_log = ctypes.create_string_buffer(16384)
    error_log = ctypes.create_string_buffer(16384)
    # CU_JIT_* enum values from cuda.h. Buffer sizes are passed as pointer-sized
    # integer values; buffers themselves are passed as pointers.
    options = (ctypes.c_int * 4)(4, 3, 6, 5)
    option_values = (ctypes.c_void_p * 4)(
        ctypes.c_void_p(len(info_log)),
        ctypes.cast(info_log, ctypes.c_void_p),
        ctypes.c_void_p(len(error_log)),
        ctypes.cast(error_log, ctypes.c_void_p),
    )
    t0 = time.perf_counter()
    load_code = driver.cuModuleLoadDataEx(
        ctypes.byref(module),
        ctypes.cast(ptx_buf, ctypes.c_void_p),
        len(options),
        ctypes.cast(options, ctypes.c_void_p),
        ctypes.cast(option_values, ctypes.c_void_p),
    )
    if load_code != 0:
        detail = error_log.value.decode("utf-8", "replace").strip()
        raise RuntimeError(f"PTX JIT log: {detail}")
    compile_ms = (time.perf_counter() - t0) * 1000.0

    function = ctypes.c_void_p()
    check(
        driver.cuModuleGetFunction(
            ctypes.byref(function), module, b"glim_bmma_probe"
        ),
        "cuModuleGetFunction",
        driver,
    )
    out_ptr = ctypes.c_uint64(output.data_ptr())
    params = (ctypes.c_void_p * 1)(
        ctypes.cast(ctypes.byref(out_ptr), ctypes.c_void_p)
    )
    check(
        driver.cuLaunchKernel(
            function, 1, 1, 1, 32, 1, 1, 0, None, params, None
        ),
        "cuLaunchKernel",
        driver,
    )
    torch.cuda.synchronize()
    observed = [int(v) for v in output.cpu().tolist()]
    check(driver.cuModuleUnload(module), "cuModuleUnload", driver)

    expected = [0, 256]
    passed = observed == expected
    result = {
        "experiment": "GLIM3_684_BMMA_RUNTIME_PROBE",
        "scope": "engineering feasibility only; no model, corpus, training, or score",
        "gpu": {
            "name": props.name,
            "uuid": uuid,
            "compute_capability": [props.major, props.minor],
        },
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "ptx": {
            "version": "7.1",
            "target": "sm_80 JIT on sm_86",
            "instruction": "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.{xor,and}.popc",
            "jit_compile_ms": compile_ms,
        },
        "expected": expected,
        "observed": observed,
        "pass": passed,
        "verdict": "BMMA_RUNTIME_AVAILABLE" if passed else "KILL_BMMA_RUNTIME",
    }
    OUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not passed:
        raise AssertionError(f"BMMA result mismatch: {observed} != {expected}")


if __name__ == "__main__":
    main()
