"""Final artifact verification; no model execution, fitting, or new data."""
import ast
import ctypes
import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

START = time.perf_counter()
HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "_glim_program_discovery_check_20260909"
REPORT = HERE.parent / "GLIM_주소조회와_빈도예측_경쟁학습_CPU결과_2026-09-09.md"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Memory(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [(n, ctypes.c_size_t) for n in (
        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
        "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]


def peak_memory():
    k, p = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("psapi", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    p.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Memory), ctypes.c_ulong]
    m = Memory()
    m.cb = ctypes.sizeof(m)
    if not p.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(m), m.cb):
        raise OSError("Cannot measure memory")
    return m.PeakWorkingSetSize


r, a, lock, started = [load(HERE / n) for n in ("RESULT.json", "INDEPENDENT_AUDIT.json", "MODEL_LOCK.json", "RUN_STARTED.json")]
assert all(r["gates"].values()) and a["status"] == "PASS_INDEPENDENT_MODE_COMPETITION_AUDIT"
assert not (HERE / "FAILURE.json").exists()
assert r["model_lock_sha256"] == sha(HERE / "MODEL_LOCK.json")
for path, value in started["hashes"].items():
    assert sha(path) == value
previous_completion = load(OLD / "COMPLETION.json")
for name, value in previous_completion["files_sha256"].items():
    assert sha(OLD / name) == value
assert sha(previous_completion["report"]) == previous_completion["report_sha256"]
for path in HERE.glob("*.py"):
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
links = re.findall(r"\]\((D:/[^)]+)\)", REPORT.read_text(encoding="utf-8"))
assert links and all(Path(p).is_file() for p in links)

old_lock = load(OLD / "MODEL_LOCK.json")
raw_chars, documents, max_score_arithmetic_error = 0, 0, 0.
for condition, record in lock["conditions"].items():
    assert record["programs"] == old_lock["conditions"][condition]["programs"]
    assert record["base"] == old_lock["conditions"][condition]["base"]
    assert sha(HERE / f"{condition}_TRAIN_STATE.json") == record["train_state_sha256"]
    for split in ("CAL", "EVAL"):
        rows = [json.loads(s) for s in (HERE / f"{condition}_{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert all(set(d) == {"id", "text"} for d in rows)
        raw_chars += sum(len(d["text"]) for d in rows)
        documents += len(rows)
    for name, score in r["conditions"][condition]["scores"].items():
        t = score["totals"]
        assert t["raw_chars"] == 6384 and t["eos_count"] == 48
        assert abs(sum(d["raw_bits"] for d in score["documents"])-t["raw_bits"]) < 1e-8
        max_score_arithmetic_error = max(max_score_arithmetic_error, abs(t["total_bits"]-t["raw_bits"]-t["eos_bits"]))
    for name, delta in r["conditions"][condition]["contrasts"].items():
        arm = name.removeprefix("gain_over_").removesuffix("_bits")
        expected = r["conditions"][condition]["scores"][arm]["totals"]["total_bits"] - r["conditions"][condition]["scores"]["COMBINED"]["totals"]["total_bits"]
        assert abs(delta-expected) < 1e-8
assert raw_chars == r["resources"]["generated_raw_chars"] == 31920 and documents == 240

files = sorted(p for p in HERE.iterdir() if p.is_file())
hashes = {p.name: sha(p) for p in files}
size = sum(p.stat().st_size for p in files)
report_hash = sha(REPORT)
verification_peak = peak_memory()
verification_sec = time.perf_counter()-START
cumulative_sec = a["resources"]["cumulative_instrumented_sec"]+verification_sec
assert size < 16*2**20 and cumulative_sec < 30 and verification_peak < 192*2**20
assert a["resources"]["cumulative_model_char_steps"] < 6000000
completion = {"status": "COMPLETE_MODE_COMPETITION_COMPONENT_LIMITED_SYNTHETIC",
    "verified_utc": datetime.now(timezone.utc).isoformat(), "report": str(REPORT), "report_sha256": report_hash,
    "files_sha256": hashes, "artifact_files_before_completion": len(files), "artifact_bytes_before_completion": size,
    "protected_hashes_validated": len(started["hashes"]),
    "previous_component_files_validated_unchanged": len(previous_completion["files_sha256"]),
    "report_links_validated": len(links), "documents": documents, "raw_chars": raw_chars,
    "score_arithmetic_max_error_bits": max_score_arithmetic_error,
    "final_verification_sec": verification_sec, "final_verification_peak_working_set_bytes": verification_peak,
    "cumulative_instrumented_sec_including_verification": cumulative_sec,
    "timing_scope": "Sum of recorded experiment, independent audit and final verification intervals; excludes completion JSON serialization",
    "cumulative_model_char_steps": a["resources"]["cumulative_model_char_steps"],
    "learning_and_score_changes_after_model_lock": False, "natural_training_or_gpu": False,
    "next_open_question": "Discover address, value and condition boundaries without the supplied three-word grammar"}
with (HERE / "COMPLETION.json").open("x", encoding="utf-8") as file:
    json.dump(completion, file, ensure_ascii=False, indent=2)
print(json.dumps(completion | {"files_sha256": "saved in artifact"}, ensure_ascii=False))
