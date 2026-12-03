from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np


MEMBERS = (
    "keys.npy",
    "zero16.npy",
    "one16.npy",
    "overflow_positions.npy",
    "overflow_zero.npy",
    "overflow_one.npy",
    "short_zero.npy",
    "short_one.npy",
    "stats.npy",
    "codes.npy",
    "lengths.npy",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("GLIM4_LCC_TRUE_100M_PACKED_20260826.npz"))
    parser.add_argument("--output", type=Path, default=Path("GLIM4_A_ELCC_TRUE_100M_EXTERNAL_20260830/TRUE"))
    parser.add_argument("--result", type=Path, default=Path("GLIM4_A_ELCC_TRUE_100M_EXTERNAL_RESULT_20260830.json"))
    parser.add_argument("--resume-temp", type=Path)
    args = parser.parse_args()
    source = args.input.resolve()
    output = args.output.resolve()
    result_path = args.result.resolve()
    if output.exists() or result_path.exists():
        raise FileExistsError("refusing to overwrite output")
    source_hash = sha256_file(source)
    expected_hash = "dcd164bb0776096b951f6256eec9f2fdbf7c8a875c56a8bdfaab9071a020caec"
    if source_hash != expected_hash:
        raise RuntimeError("sealed NPZ SHA mismatch")

    if args.resume_temp is not None:
        temp = args.resume_temp.resolve()
        expected_parent = output.parent.parent.resolve()
        if temp.parent != expected_parent or not temp.name.startswith("_lcc100_external_"):
            raise RuntimeError("resume temp is outside the exact workspace target")
        manifest = json.loads((temp / "manifest.json").read_text(encoding="utf-8"))
        if manifest["configuration"]["source_npz_sha256"] != source_hash:
            raise RuntimeError("resume source hash mismatch")
        if set(manifest["arrays"]) != {Path(name).stem for name in MEMBERS}:
            raise RuntimeError("resume member set mismatch")
        for entry in manifest["arrays"].values():
            path = temp / entry["file"]
            if path.stat().st_size != entry["file_bytes"] or sha256_file(path) != entry["file_sha256"]:
                raise RuntimeError(f"resume member verification failed: {path.name}")
        output.parent.mkdir(parents=True, exist_ok=True)
        temp.rename(output)
        result = {
            "schema": "GLIM4_A_ELCC_TRUE_100M_EXTERNAL_RESULT_V1",
            "verdict": "PASS_LCC_TRUE_100M_BYTE_EXACT_EXTERNALIZE",
            "source_npz_sha256": source_hash,
            "live_rows": int(manifest["arrays"]["keys"]["shape"][0]),
            "overflow_rows": int(manifest["arrays"]["overflow_positions"]["shape"][0]),
            "deployed_bytes": int(manifest["deployed_bytes"]),
            "raw_array_bytes": int(manifest["raw_array_bytes"]),
            "checks": manifest["checks"],
            "resumed_after_closed_mmap_handle": True,
            "manifest_sha256": sha256_file(output / "manifest.json"),
            "code_sha256": sha256_file(Path(__file__).resolve()),
        }
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    temp = Path(tempfile.mkdtemp(prefix="_lcc100_external_", dir=output.parent.parent))
    with zipfile.ZipFile(source) as archive:
        names = tuple(item.filename for item in archive.infolist())
        if names != MEMBERS:
            raise RuntimeError(f"unexpected NPZ members: {names}")
        for name in MEMBERS:
            with archive.open(name) as reader, (temp / name).open("wb") as writer:
                shutil.copyfileobj(reader, writer, length=8 << 20)

    arrays = {
        Path(name).stem: np.load(temp / name, mmap_mode="r", allow_pickle=False)
        for name in MEMBERS
    }
    keys = arrays["keys"]
    zero = arrays["zero16"]
    one = arrays["one16"]
    positions = arrays["overflow_positions"]
    overflow_zero = arrays["overflow_zero"]
    overflow_one = arrays["overflow_one"]
    checks = {
        "keys_sorted_unique": bool(np.all(keys[1:] > keys[:-1])),
        "primary_shapes_equal": keys.shape == zero.shape == one.shape,
        "overflow_shapes_equal": positions.shape == overflow_zero.shape == overflow_one.shape,
        "overflow_positions_sorted_unique": bool(
            positions.size < 2 or np.all(positions[1:] > positions[:-1])
        ),
        "overflow_positions_in_range": bool(
            positions.size == 0 or int(positions[-1]) < keys.size
        ),
        "overflow_zero_base_exact": bool(
            np.array_equal(zero[positions], np.minimum(overflow_zero, 65535).astype(np.uint16))
        ),
        "overflow_one_base_exact": bool(
            np.array_equal(one[positions], np.minimum(overflow_one, 65535).astype(np.uint16))
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"externalized array validation failed: {checks}")

    entries = {}
    deployed_bytes = 0
    raw_array_bytes = 0
    for name in MEMBERS:
        path = temp / name
        array = arrays[Path(name).stem]
        entries[Path(name).stem] = {
            "file": name,
            "dtype": str(array.dtype),
            "shape": list(array.shape),
            "array_bytes": int(array.nbytes),
            "file_bytes": path.stat().st_size,
            "file_sha256": sha256_file(path),
        }
        deployed_bytes += path.stat().st_size
        raw_array_bytes += int(array.nbytes)
    manifest = {
        "schema": "GLIM4_A_ELCC_TRUE_100M_EXTERNAL_V1",
        "arm": "TRUE",
        "configuration": {
            "train_chars": 100_000_000,
            "source_npz": source.name,
            "source_npz_sha256": source_hash,
            "conversion": "byte-exact stored NPY member extraction; no retraining",
        },
        "arrays": entries,
        "deployed_bytes": deployed_bytes,
        "raw_array_bytes": raw_array_bytes,
        "checks": checks,
    }
    live_rows = int(keys.size)
    overflow_rows = int(positions.size)
    (temp / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    del keys, zero, one, positions, overflow_zero, overflow_one, arrays, array
    gc.collect()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp.rename(output)
    result = {
        "schema": "GLIM4_A_ELCC_TRUE_100M_EXTERNAL_RESULT_V1",
        "verdict": "PASS_LCC_TRUE_100M_BYTE_EXACT_EXTERNALIZE",
        "source_npz_sha256": source_hash,
        "live_rows": live_rows,
        "overflow_rows": overflow_rows,
        "deployed_bytes": deployed_bytes,
        "raw_array_bytes": raw_array_bytes,
        "checks": checks,
        "manifest_sha256": sha256_file(output / "manifest.json"),
        "code_sha256": sha256_file(Path(__file__).resolve()),
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
