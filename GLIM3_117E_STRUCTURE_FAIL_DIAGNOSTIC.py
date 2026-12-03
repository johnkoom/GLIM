#!/usr/bin/env python3
"""Read-only rejection audit for the GLIM3 117E structural failure."""

from __future__ import annotations

from collections import Counter, defaultdict
import json

import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_117A_NATURAL_PARTICIPANT_THREE_LAYER_PREFLIGHT as a117
import GLIM3_117C_NOMINAL_PARADIGM_LEDGER_PREFLIGHT as c117
import GLIM3_117D_SCOPE_GENERATION_SCANNER_PREFLIGHT as d117
import GLIM3_117E_SYLLABLE_COMPLETE_SCOPE_PREFLIGHT as e117


def main() -> None:
    cache = json.loads(
        e117.DEFAULT_LEDGER_CACHE.read_text(encoding="utf-8")
    )
    qualified = {base: {} for base in cache["bases"]}
    source = d114.load_114c_result(a117.DEFAULT_SOURCE_114C)
    pairs = d114.frozen_pairs_from_result(source)
    endpoints = {word for pair in pairs for word in pair}

    old_endpoint = Counter()
    new_endpoint = Counter()
    rejected = Counter()
    examples: dict[str, list[dict[str, str]]] = defaultdict(list)

    for event in c117.iter_filtered(e117.DEFAULT_CORPUS, qualified):
        old = d117.scope_audit(event)
        if not old["passed"]:
            continue
        roles = [
            role for role, entity in (
                ("S", event.subject_entity),
                ("O", event.object_entity),
            )
            if entity in endpoints
        ]
        if not roles:
            continue
        for role in roles:
            old_endpoint[role] += 1

        new = e117.complete_scope_audit(event)
        if new["passed"]:
            for role in roles:
                new_endpoint[role] += 1
            continue

        reasons = []
        participant = new["participant_form"]
        if participant["nominalized_participants"]:
            reasons.append("participant_nominalizer")
        if participant["subject_connective_collision"]:
            reasons.append("subject_connective_collision")
        if new["gates_subject_to_object"]:
            reasons.append("gate_subject_to_object")
        if new["gates_object_to_predicate"]:
            reasons.append("gate_object_to_predicate")
        if new["object_demoters"]:
            reasons.append("object_demoter")
        for reason in reasons:
            for role in roles:
                rejected[(role, reason)] += 1
            if len(examples[reason]) < 8:
                examples[reason].append(
                    {
                        "event_id": event.event_id,
                        "sentence": event.sentence,
                        "subject": event.subject_surface,
                        "object": event.object_surface,
                        "predicate": event.predicate,
                        "s_to_o": ",".join(new["gates_subject_to_object"]),
                        "o_to_p": ",".join(new["gates_object_to_predicate"]),
                        "nominalized": json.dumps(
                            participant["nominalized_participants"],
                            ensure_ascii=False,
                        ),
                    }
                )

    print(
        json.dumps(
            {
                "old_endpoint_occurrences": dict(old_endpoint),
                "new_endpoint_occurrences": dict(new_endpoint),
                "rejected_counts": {
                    f"{role}:{reason}": count
                    for (role, reason), count in sorted(rejected.items())
                },
                "examples": examples,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
