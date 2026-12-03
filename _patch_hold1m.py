from pathlib import Path
p = Path("GLIM4_01_GLIMBIT_HOLD1M_ANNEAL_SCALING_LOCAL.py")
t = p.read_text(encoding="utf-8")
repls = [
("GLIM4_01_GLIMBIT_BIT_ANNEAL_SCALING_V1", "GLIM4_01_GLIMBIT_HOLD1M_ANNEAL_SCALING_V1"),
("PASS_GLIMBIT_ANNEAL_SMOKE", "PASS_GLIMBIT_HOLD1M_SMOKE"),
("PASS_GLIMBIT_ANNEAL_RUN", "PASS_GLIMBIT_HOLD1M_RUN"),
("FAIL_GLIMBIT_ANNEAL_RUN", "FAIL_GLIMBIT_HOLD1M_RUN"),
('parser.add_argument("--bit-anneal-chars", type=int, default=10_000_000)',
 'parser.add_argument("--bit-anneal-chars", type=int, default=10_000_000)\n    parser.add_argument("--bit-hold-chars", type=int, default=1_000_000)'),
('"bit_anneal_chars": args.bit_anneal_chars,',
 '"bit_anneal_chars": args.bit_anneal_chars,\n        "bit_hold_chars": args.bit_hold_chars,'),
]
for a,b in repls:
    if a not in t:
        raise SystemExit(f"missing {a!r}")
    t = t.replace(a,b)
scale_old = "bit_scale = max(0.0, 1.0 - targets_seen / max(args.bit_anneal_chars, 1))"
scale_new = """hold = max(args.bit_hold_chars, 0)
            anneal = max(args.bit_anneal_chars, hold + 1)
            if targets_seen <= hold:
                bit_scale = 1.0
            else:
                bit_scale = max(0.0, 1.0 - (targets_seen - hold) / (anneal - hold))"""
if t.count(scale_old) < 2:
    raise SystemExit(f"scale count {t.count(scale_old)}")
t = t.replace(scale_old, scale_new)
eval_old = "eval_bit_scale = max(0.0, 1.0 - marker / max(args.bit_anneal_chars, 1))"
eval_new = """hold = max(args.bit_hold_chars, 0)
        anneal = max(args.bit_anneal_chars, hold + 1)
        if marker <= hold:
            eval_bit_scale = 1.0
        else:
            eval_bit_scale = max(0.0, 1.0 - (marker - hold) / (anneal - hold))"""
t = t.replace(eval_old, eval_new)
final_old = "final_bit_scale = max(0.0, 1.0 - markers[-1] / max(args.bit_anneal_chars, 1))"
final_new = """hold = max(args.bit_hold_chars, 0)
    anneal = max(args.bit_anneal_chars, hold + 1)
    if markers[-1] <= hold:
        final_bit_scale = 1.0
    else:
        final_bit_scale = max(0.0, 1.0 - (markers[-1] - hold) / (anneal - hold))"""
if t.count(final_old) < 1:
    raise SystemExit("final missing")
t = t.replace(final_old, final_new)
p.write_text(t, encoding="utf-8")
print("ok", t.count("bit_hold_chars"), t.count("PASS_GLIMBIT_HOLD1M"))
