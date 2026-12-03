# B86 pre-evaluation certification failure

WATCH02 stopped in the last NONE_MASS fit at the local-gradient <=.001 assertion. It wrote no MODEL, TRAIN_FREEZE or HIDDEN/EVAL result. The run's fit results lived in memory and were lost; the original fit_mass asserted before recording the failed optimizer result. Preserve code, LOCK, stdout/stderr and watch limits. Scientific state is INCONCLUSIVE_OPTIMIZATION, not natural quality failure.

The contract forbids automatic solver restart/tuning after failure. No new fit is authorized here. Diagnose only the fixed mass-shift objective/gradient at zero and a fixed linspace(-.6,.6,16), using the existing FIT2051 eligible rows. Compare finite differences and independent scalar probability/objective formulas. This can expose a formula bug; it cannot recover the failed optimizer's lost final parameters, final gradient, termination reason or prove why it stopped.

Prepare core_v2 with only an optimizer-attempt record before the assertion, preserve original. Check AST equivalence after deleting that write. No natural execution of core_v2. All watched attempts cumulative120sec and512MiB/threads1 remain; diagnostic <=12sec. No new hidden/EVAL scoring, data, class/group changes or threshold weakening.
