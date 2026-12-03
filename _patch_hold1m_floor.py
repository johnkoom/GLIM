from pathlib import Path

p = Path("GLIM4_01_GLIMBIT_HOLD1M_ANNEAL_SCALING_LOCAL.py")
t = p.read_text(encoding="utf-8")
if "bit-scale-floor" not in t:
    t = t.replace(
        'parser.add_argument("--bit-hold-chars", type=int, default=1_000_000)',
        'parser.add_argument("--bit-hold-chars", type=int, default=1_000_000)\n'
        '    parser.add_argument("--bit-scale-floor", type=float, default=0.05)',
    )
    t = t.replace(
        '"bit_hold_chars": args.bit_hold_chars,',
        '"bit_hold_chars": args.bit_hold_chars,\n        "bit_scale_floor": args.bit_scale_floor,',
    )
t = t.replace(
    "bit_scale = max(0.0, 1.0 - (targets_seen - hold) / (anneal - hold))",
    "bit_scale = max(args.bit_scale_floor, 1.0 - (targets_seen - hold) / (anneal - hold))",
)
t = t.replace(
    "eval_bit_scale = max(0.0, 1.0 - (marker - hold) / (anneal - hold))",
    "eval_bit_scale = max(args.bit_scale_floor, 1.0 - (marker - hold) / (anneal - hold))",
)
t = t.replace(
    "final_bit_scale = max(0.0, 1.0 - (markers[-1] - hold) / (anneal - hold))",
    "final_bit_scale = max(args.bit_scale_floor, 1.0 - (markers[-1] - hold) / (anneal - hold))",
)
p.write_text(t, encoding="utf-8")
print("floor", t.count("bit_scale_floor"), "anneal_max0", t.count("max(0.0, 1.0 - (targets_seen"))
