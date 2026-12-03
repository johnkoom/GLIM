#!/usr/bin/env python3
"""Single-shot structural episode pointer chosen by minimum address occupancy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import GLIM4_01_STRUCTURAL_EPISODE_POINTER_AUDIT as parent
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DESIGN = ROOT / "GLIM4_01_MINIMUM_DESCRIPTION_EPISODE_POINTER_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_MINIMUM_DESCRIPTION_EPISODE_POINTER_10M.json"


class MinimumDescriptionAnchorCache(parent.AnchorCache):
    def candidates(
        self,
        context: parent.echo.WordFrame,
        current_position: int,
    ) -> tuple[list[parent.AnchorRecord], list[tuple[parent.AnchorRecord, int]], int]:
        exact = self._recent(self.exact_index, context.exact_key, current_position)
        reads = len(exact)
        best_rank: tuple[int, int, int] | None = None
        best_record: parent.AnchorRecord | None = None
        for key in context.canonical_keys:
            rows = self._recent(self.canonical_index, key, current_position)
            reads += len(rows)
            nonexact = [record for record in rows if record.context_exact != context.exact_key]
            distinct = {record.context_exact for record in nonexact}
            if len(distinct) < 2:
                continue
            horizon = int(key[1])
            lane = int(key[0])
            rank = (len(distinct), -horizon, lane)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_record = nonexact[0]
        canonical: list[tuple[parent.AnchorRecord, int]] = []
        if best_record is not None:
            canonical.append((best_record, 1))
        return exact, canonical, reads


def main() -> None:
    parent.AnchorCache = MinimumDescriptionAnchorCache
    parent.DESIGN = DESIGN
    parent.OUTPUT = OUTPUT
    parent.CALIBRATION_SLICE = (1_700_000, 1_800_000)
    parent.TEST_SLICE = (1_800_000, 2_000_000)
    parent.MINIMUM_CANONICAL_CONTEXTS = 1
    parent.SEED = 40_101_705
    parent.main()
    result: dict[str, Any] = json.loads(OUTPUT.read_text(encoding="utf-8"))
    passed = result["verdict"] == "PASS_STRUCTURAL_EPISODE_POINTER_TO_40M"
    result["schema"] = "GLIM4_01_MINIMUM_DESCRIPTION_EPISODE_POINTER_V1"
    result["verdict"] = (
        "PASS_MINIMUM_DESCRIPTION_EPISODE_POINTER_TO_40M"
        if passed else "KILL_MINIMUM_DESCRIPTION_EPISODE_POINTER"
    )
    result["algorithm"]["canonical_anchor_selection"] = (
        "one nearest pointer from the smallest nonexact multi-context canonical suffix bucket"
    )
    result["configuration"]["maximum_new_canonical_pointers_per_word"] = 1
    result["configuration"]["minimum_distinct_contexts_in_selected_bucket"] = 2
    result["provenance"]["runner_sha256"] = provenance.sha256_file(Path(__file__))
    result["provenance"]["parent_sha256"] = provenance.sha256_file(
        ROOT / "GLIM4_01_STRUCTURAL_EPISODE_POINTER_AUDIT.py"
    )
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

