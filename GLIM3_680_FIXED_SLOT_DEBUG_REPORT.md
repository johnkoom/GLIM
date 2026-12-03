# GLIM3-680 fixed-slot debug report

- Symptom: full run stopped before evaluation at `30,994 < 65,536`.
- Root cause: fixed capacity was incorrectly implemented as a minimum number of live edges.
- Fix: retain 65,536 physical slots and zero-pad unused slots; live offsets exclude padding.
- Regression: `--self-test-ledger` reports `fixed-slot sparse padding PASS`.
- Fresh verification: compile, smoke, full reproduction all pass; equal slot bytes confirmed.
- Status: DONE.
