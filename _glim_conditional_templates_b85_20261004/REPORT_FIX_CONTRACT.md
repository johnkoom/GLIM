# B85 reporting-only repair

WATCH04 completed model freeze and wrote all HIDDEN/EVAL prediction and eligibility arrays, then failed JSON serialization because document ids were NumPy int64. Preserve all original code, locks, model, predictions, watch logs and failure.

Recover the original run_v2 reporting tail from the saved arrays. Convert only document ids to Python int. Reuse exactly the existing all-row score definitions, controls, gates, and bootstrap 2000/8503/8504. No fitting, probability evaluation, knob changes, or new data. Remove redundant npz writes. Original in-process runtime was not saved; report null rather than invent it, and preserve WATCH04 child wall separately. The later audit may replay frozen probabilities to verify equality, but may not fit parameters.

Prelock the original run, freeze, model, split, both prediction arrays, recovery source, and exact transformed report-tail hash. Every input hash must remain unchanged after recovery. Cumulative watched-child cap remains 120 seconds including previous failures; 512MiB memory and one computational thread remain. Recovery <=12 seconds, audit <=30 seconds and the remaining cumulative budget. This fixes implementation evidence, not scientific gates.
