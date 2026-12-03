# Pre-EVAL solver change

Original SMOKE passed. Original run failed after1.510460sec in the first fixed-class probability fit: EM200 did not achieve .01nat tangent gap. No MODEL/TRAIN_FREEZE/hidden score/EVAL score was produced. Preserve original core/run/LOCK/WATCH01/02. This is an optimizer-accuracy failure, not a demonstrated natural-quality failure or a discovered implementation bug.

Version2 changes only the numerical solution of the same pi objective. First20 updates are EM, then constrained Newton with exact arrowhead Hessian and positivity/Armijo checks, within the SAME200-update cap. K4, six membership rounds, vocabulary128, hidden-cell hash, gap.01, alpha1/64, model hypotheses/gates and cumulative120sec512MiB stay unchanged. Source/context membership search remains six rounds and uncertified globally. Original fitting functions call the replaced in-process fit_weights, with immutable original files and explicit wrapper import; no hidden file edits.

Add real constrained-Newton geometry/finite-difference smoke before natural version2. All attempts count against original120sec cap. Freeze new code and this patch before executing, require pi certification before first hidden/EVAL scores. No evaluation-directed repair or hyperparameter tuning.
