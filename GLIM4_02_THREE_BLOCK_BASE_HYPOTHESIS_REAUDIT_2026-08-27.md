# GLIM4-02 three-block base-hypothesis re-audit

## Verdict

`BASE_HYPOTHESIS_REJECTED__NO_ADMISSIBLE_NEXT_EXPERIMENT_YET`

## Three consecutive blocks

1. PLSB carried distant bits and composed unseen Hangul, but its role/source order was fixed. It proved transport and composition, not content selection.
2. Variable-layout GRBE removed that shortcut. Local eligibility produced TRUE `6.972119 BPC`, but learned TRUE was worse than FROZEN and marker ablations were nearly harmless.
3. Exact surrogate-BPTT restored recurrent cross-neuron credit. TRUE was still worse than FROZEN by `0.340438 BPC`; deleting markers improved TRUE by `0.293252 BPC`, while deleting source content hurt by `1.331303~1.985867 BPC`.

The model learned that source bits matter, but not which marker binds which source.

## Why the earlier successful bodies succeeded

- RWKV succeeds by learning multi-timescale contextual statistics in a continuous recurrent state.
- xLSTM improves by storing dynamic key-value relations in a matrix and reading them with a current query.
- Muon improved optimization of the same large xLSTM body; it did not add a GLIM computation primitive.
- The PLSB synthetic win was a fixed-layout memory/composition result, not evidence that a shared spike reservoir discovered role binding.

Thus the common success factor is trainable contextual relation capacity. Canonical GLIM bits were useful input/program structure, but are not proven to be the source of the large body gain.

## Rejected base hypothesis

```text
A shared additive GLIM-bit spike state plus next-bit error will naturally discover
content-addressed role binding if transport and credit are made long enough.
```

Transport was present and exact credit was restored; binding still did not appear. The hypothesis is rejected for this family.

## Required new invariant

The next state must preserve an address-content relation as a primitive operation, and its independently recoverable relation capacity must scale with the model. A terminal readout must not be asked to reconstruct a relation already mixed into one anonymous vector.

However, the obvious realizations are not new candidates:

- outer-product/key-value state reduces to mLSTM, fast weights, or associative memory;
- multiplicative input-state tensors reduce to second-order RNN/KPS/TAPES;
- XOR/XNOR binding reduces to prior VSA/binary-relation trials;
- explicit role slots solve the synthetic label by construction and do not create a natural predictive brain.

Therefore another GPU experiment now would be a renamed retry.

## Direction retained

The active research goal remains, but the valid architecture boundary is:

```text
general predictive relation state
+ exact GLIM program/compiler for legal bitstream execution, shared jamo composition,
  and unseen-character handling
```

The next work is theory-only until an update/read algebra survives reduction against the families above and supplies a causal collision test that those families cannot already implement at the same state cost.

## Evidence

- `GLIM4_02_PLSB_POST_SYNTHETIC_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_02_PLSB_VS_RWKV_MATCHED_POST_AUDIT_2026-08-26.md`
- `GLIM4_02_GRBE_CONTENT_SELECTION_POST_AUDIT_2026-08-27.md`
- `GLIM4_02_GRBE_EXACT_CREDIT_CEILING_POST_AUDIT_2026-08-27.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM3_700_KPS_FUSED_CUDA_판정.md`
- `GLIM3_701_TAPES_판정.md`
- `GLIM4_BASE_HYPOTHESIS_DIRECTION_AUDIT_2026-08-26.md`
