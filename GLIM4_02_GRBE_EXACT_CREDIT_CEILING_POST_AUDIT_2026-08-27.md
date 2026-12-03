# GLIM4-02 GRBE exact-credit ceiling post-audit

## Verdict

`GRBE_CONTENT_SELECTION_FAMILY_CLOSED__STATE_BINDING_FAILS_EVEN_WITH_EXACT_CREDIT`

## Controlled result

- Same data, split, initialization, state size, and readout as the failed local-credit run.
- Only the learning-credit path changed to exact time-unrolled surrogate-BPTT.
- TRUE held-out BPC: `7.056074`.
- FROZEN-body held-out BPC: `6.715636`; learning the recurrent body made BPC `0.340438` worse.
- Removing both role markers improved BPC by `0.293252`.
- Swapping the role markers changed BPC by only `+0.224187`.
- Removing the cho source or jung source hurt BPC by `+1.985867` and `+1.331303`.
- Exact body gradients were nonzero, all values were finite, and strict reload error was `0`.

## Root-cause separation

Exact recurrent credit did not restore marker use. The state transports source content, but its anonymous additive mixture does not retain the relation **which marker selected which source**. The output can exploit source marginals and canonical Hangul structure without learning role-content binding.

Therefore the prior local eligibility approximation was not the primary failure. More epochs, wider state, WTA sparsity, another decay constant, or replacing the optimizer would tune a state algebra that already discards the needed relation.

## Family boundary

Closed: the present GRBE design family consisting of a shared additive LIF reservoir plus a terminal readout for content selection.

Not disproved: bit-stream learning, SNNs in general, or a state update whose primitive operation preserves address-content binding.

## Retroactive consequence

The earlier PLSB success used the fixed sequence `MARK_CHO, source_cho, MARK_JUNG, source_jung`. It did not contain this variable-layout marker ablation. Therefore its long-delay result remains evidence for transport and unseen Hangul composition, but not for content-addressed selection. Its apparent role binding can be explained by fixed position, just as the first GRBE test was.

## Next admissible hypothesis

The next experiment must introduce a genuinely different state algebra in which a GLIM role bit and a later GLIM content bit leave a recoverable joint trace. It must prove that trace on a collision-controlled synthetic task before any natural-language or scaling run. A larger lookup ledger, attention/embedding detour, or GRBE hyperparameter sweep is not admissible.

## Provenance

- code SHA256: `7D36DEFD7C2384A894FCF7089DE8FC931E81BFCB8F4D8966CBE1D1C65D1EDA02`
- contract SHA256: `8696226C78D5E11131D48069D5E59FADEE80FD455EAA1982B157FB570A243EFB`
- result SHA256: `6ABB7184F04F7825409EAB65D384E5070E0DDEF5DF67DBD8F93F2BD32400E936`
- checkpoint SHA256: `1941D983F5682E195EFE21FDFDB4540CCFEB51681C7B4993C972D3C16A41B627`
