#!/usr/bin/env python3
"""Build the self-contained one-cell GLIM3 606 Colab script."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "GLIM3_601_BINARY_NEXT_CONCEPT_COLAB.py"
TAIL = ROOT / "GLIM3_606_GLIM_LATENT_PATCH_LOCAL.py"
OUTPUT = ROOT / "GLIM3_606_GLIM_LATENT_PATCH_COLAB.py"


def main():
    base = BASE.read_text(encoding="utf-8-sig")
    marker = '\nif __name__ == "__main__":\n    main_601()\n'
    if marker not in base:
        raise RuntimeError("GLIM3 601 main guard not found")
    base = base.rsplit(marker, 1)[0].rstrip() + "\n"

    tail = TAIL.read_text(encoding="utf-8-sig")
    import_line = "import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim"
    replacement = "import sys\nglim = sys.modules[__name__]"
    if import_line not in tail:
        raise RuntimeError("606 base import not found")
    tail = tail.replace(import_line, replacement, 1)

    banner = (
        "\n\n# ============================================================\n"
        "# GLIM3 606 dynamic GLIM-address patch experiment\n"
        "# ============================================================\n"
    )
    OUTPUT.write_text(base + banner + tail, encoding="utf-8", newline="\n")
    print(f"[BUILD] {OUTPUT} bytes={OUTPUT.stat().st_size:,}")


if __name__ == "__main__":
    main()
